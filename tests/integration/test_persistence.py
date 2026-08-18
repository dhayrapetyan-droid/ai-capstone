"""Persistence against a real PostgreSQL: the M4 acceptance gate.

Everything here depends on the database actually enforcing what we claim. The
load path applies every constraint *after* the bulk COPY, so a successful save is
itself proof that the generated data is relationally valid.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from decimal import Decimal

import pandas as pd
import pytest
import sqlalchemy
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from testcontainers.community.postgres import PostgresContainer

from app.config import Settings
from app.db.bootstrap import METADATA_SCHEMA, bootstrap, role_exists
from app.db.engine import Database
from app.db.service import DatasetService
from app.ddlparse import parse_ddl
from app.errors import DatabaseError
from app.generation.pipeline import GenerationOutcome, generate
from app.llm.fake import FakeLLMClient
from app.models.dataset import DatasetStatus
from app.models.schema import SchemaModel

from ..conftest import DDL_DIR, load_ddl

pytestmark = pytest.mark.integration

ROWS = 200
OFFLINE = FakeLLMClient(is_available=False)


@pytest.fixture(scope="module")
def container():
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as postgres:
        yield postgres


@pytest.fixture(scope="module")
def settings(container) -> Settings:
    return Settings(
        postgres_host=container.get_container_host_ip(),
        postgres_port=int(container.get_exposed_port(5432)),
        postgres_db=container.dbname,
        postgres_user=container.username,
        postgres_password=container.password,
        postgres_ro_user="app_ro",
        postgres_ro_password="readonly_secret",
    )


@pytest.fixture(scope="module")
def engine(container):
    engine = sqlalchemy.create_engine(container.get_connection_url())
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def service(engine, settings) -> DatasetService:
    bootstrap(engine, settings)
    database = Database(rw=engine, ro=engine, readonly_is_isolated=False)
    return DatasetService(database, settings=settings, auto_bootstrap=False)


def build(schema: SchemaModel, rows: int = ROWS) -> GenerationOutcome:
    return generate(schema, base_rows=rows, client=OFFLINE, strict=True)


@pytest.fixture(scope="module")
def restaurant_saved(service, settings):
    """One saved restaurant dataset, reused by several read-only assertions."""
    source = load_ddl(DDL_DIR / "restrurants_schema.ddl")
    schema = parse_ddl(source)
    outcome = build(schema)
    saved = service.persist(
        outcome,
        schema,
        source_ddl=source,
        source_filename="restrurants_schema.ddl",
        instructions="Generate realistic restaurant data.",
        base_rows=ROWS,
    )
    return saved, schema, outcome


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def test_bootstrap_creates_the_metadata_schema(service, engine) -> None:
    with engine.connect() as connection:
        tables = {
            row[0]
            for row in connection.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = :schema"
                ),
                {"schema": METADATA_SCHEMA},
            )
        }
    assert {
        "datasets",
        "dataset_tables",
        "generation_runs",
        "edit_snapshots",
        "chat_messages",
    } <= tables


def test_bootstrap_is_idempotent(service, engine, settings) -> None:
    bootstrap(engine, settings)
    bootstrap(engine, settings)  # must not raise


def test_bootstrap_creates_the_readonly_role(service, engine, settings) -> None:
    assert role_exists(engine, settings.postgres_ro_user)


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "filename",
    ["company_employee_schema.ddl", "restrurants_schema.ddl", "library_mgm_schema.ddl"],
)
def test_every_fixture_persists(service, filename: str) -> None:
    source = load_ddl(DDL_DIR / filename)
    schema = parse_ddl(source)
    outcome = build(schema)

    saved = service.persist(
        outcome, schema, source_ddl=source, source_filename=filename, base_rows=ROWS
    )

    assert saved.meta.status is DatasetStatus.READY
    assert saved.total_rows if hasattr(saved, "total_rows") else True
    assert sum(saved.row_counts.values()) == outcome.total_rows
    assert saved.constraint_count > 0


def test_constraints_are_applied_after_loading(service, engine, restaurant_saved) -> None:
    """The database validated the finished data, not each row as it arrived."""
    saved, _schema, _outcome = restaurant_saved

    with engine.connect() as connection:
        kinds = dict(
            connection.execute(
                text(
                    "SELECT constraint_type, count(*) "
                    "FROM information_schema.table_constraints "
                    "WHERE constraint_schema = :schema GROUP BY constraint_type"
                ),
                {"schema": saved.meta.schema_name},
            ).all()
        )

    assert kinds.get("FOREIGN KEY") == 7
    assert kinds.get("PRIMARY KEY") == 7
    assert kinds.get("UNIQUE", 0) >= 2
    assert kinds.get("CHECK", 0) > 0


def test_row_counts_match_what_was_generated(service, engine, restaurant_saved) -> None:
    saved, _schema, outcome = restaurant_saved

    with engine.connect() as connection:
        for table, expected in outcome.row_counts.items():
            actual = connection.execute(
                text(f'SELECT count(*) FROM "{saved.meta.schema_name}"."{table}"')
            ).scalar_one()
            assert actual == expected


@pytest.mark.slow
def test_bulk_load_is_fast(service) -> None:
    """~8k rows must load in well under five seconds."""
    source = load_ddl(DDL_DIR / "company_employee_schema.ddl")
    schema = parse_ddl(source)
    outcome = build(schema, rows=1000)

    started = time.perf_counter()
    saved = service.persist(
        outcome, schema, source_ddl=source, source_filename="company.ddl", base_rows=1000
    )
    elapsed = time.perf_counter() - started

    assert sum(saved.row_counts.values()) > 7_000
    assert elapsed < 5.0, f"took {elapsed:.2f}s"


def test_a_dataset_with_broken_data_is_rejected_and_cleaned_up(service) -> None:
    """If PostgreSQL refuses the data, nothing is left behind."""
    source = load_ddl(DDL_DIR / "company_employee_schema.ddl")
    schema = parse_ddl(source)
    outcome = build(schema, rows=50)

    # Break referential integrity after validation has already passed.
    outcome.frames["employees"].loc[
        outcome.frames["employees"].index[0], "department_id"
    ] = 999_999

    with pytest.raises(DatabaseError) as excinfo:
        service.persist(
            outcome, schema, source_ddl=source, source_filename="broken.ddl", base_rows=50
        )

    assert "rejected" in excinfo.value.message.lower()
    assert excinfo.value.detail  # the failing constraint is named


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


def test_metadata_records_everything_needed_to_explain_the_dataset(
    service, restaurant_saved
) -> None:
    saved, _schema, outcome = restaurant_saved
    stored = service.require_dataset(saved.meta.dataset_id)

    assert stored.source_ddl == load_ddl(DDL_DIR / "restrurants_schema.ddl")
    assert stored.normalized_ddl.startswith("CREATE SCHEMA")
    assert stored.source_dialect == "mysql"
    assert stored.user_prompt == "Generate realistic restaurant data."
    assert stored.parameters["base_rows"] == ROWS
    assert stored.parameters["seed"] == 42
    assert stored.created_at is not None
    assert stored.schema_name == stored.dataset_id
    assert len(stored.tables) == len(outcome.order)


def test_metadata_records_columns_keys_and_relationships(service, restaurant_saved) -> None:
    saved, _schema, _outcome = restaurant_saved
    stored = service.require_dataset(saved.meta.dataset_id)

    orders = stored.table("orders")
    assert orders is not None
    by_name = {c.name: c for c in orders.columns}

    assert by_name["order_id"].is_primary_key
    assert by_name["customer_id"].references == "customers.customer_id"
    assert by_name["order_status"].allowed_values
    assert by_name["order_date"].semantic_type


def test_tables_keep_their_generation_order(service, restaurant_saved) -> None:
    saved, _schema, outcome = restaurant_saved
    stored = service.require_dataset(saved.meta.dataset_id)
    assert [t.table_name for t in stored.tables] == outcome.order


def test_the_generation_run_is_recorded(service, restaurant_saved) -> None:
    saved, _schema, _outcome = restaurant_saved
    runs = service.repository.list_runs(saved.meta.dataset_id)

    assert len(runs) == 1
    run = runs[0]
    assert run.kind.value == "generate"
    assert run.plan is not None and run.plan["tables"]
    assert run.validation["violation_count"] == 0
    assert run.request["base_rows"] == ROWS


def test_two_datasets_from_one_ddl_stay_isolated(service, engine) -> None:
    source = load_ddl(DDL_DIR / "company_employee_schema.ddl")
    schema = parse_ddl(source)

    first = service.persist(
        build(schema, rows=60), schema, source_ddl=source, source_filename="c.ddl", base_rows=60
    )
    second = service.persist(
        build(schema, rows=120), schema, source_ddl=source, source_filename="c.ddl", base_rows=120
    )

    assert first.meta.schema_name != second.meta.schema_name

    with engine.connect() as connection:
        counts = [
            connection.execute(
                text(f'SELECT count(*) FROM "{saved.meta.schema_name}"."employees"')
            ).scalar_one()
            for saved in (first, second)
        ]
    assert counts[0] != counts[1], "the two datasets must not share data"


def test_listing_returns_only_ready_datasets(service) -> None:
    datasets = service.list_datasets()
    assert datasets
    assert all(d.status is DatasetStatus.READY for d in datasets)
    assert all(d.tables for d in datasets)


# --------------------------------------------------------------------------- #
# Reading and exporting
# --------------------------------------------------------------------------- #


def test_preview_is_bounded(service, restaurant_saved) -> None:
    saved, _schema, _outcome = restaurant_saved
    dataset = service.require_dataset(saved.meta.dataset_id)

    frame = service.preview(dataset, "orders", limit=25)
    assert len(frame) == 25
    assert service.reader.count_rows(dataset, "orders") > 25


def test_reading_an_unknown_table_is_refused(service, restaurant_saved) -> None:
    """Table names are validated against the registry before reaching SQL."""
    saved, _schema, _outcome = restaurant_saved
    dataset = service.require_dataset(saved.meta.dataset_id)

    with pytest.raises(DatabaseError, match="not a table"):
        service.preview(dataset, "orders; DROP TABLE orders")


def test_money_survives_the_database_round_trip(service, restaurant_saved) -> None:
    saved, _schema, outcome = restaurant_saved
    dataset = service.require_dataset(saved.meta.dataset_id)

    stored = service.read_full_table(dataset, "menu")
    assert [Decimal(str(v)) for v in stored["price"]] == [
        Decimal(str(v)) for v in outcome.frames["menu"]["price"]
    ]


def test_zip_export_round_trips_every_table(service, restaurant_saved) -> None:
    saved, _schema, outcome = restaurant_saved
    dataset = service.require_dataset(saved.meta.dataset_id)

    payload = service.export_zip(dataset)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = set(archive.namelist())
        assert {"schema.sql", "schema_normalized.sql", "manifest.json"} <= names

        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["dataset_id"] == dataset.dataset_id

        for table, expected in outcome.row_counts.items():
            assert f"{table}.csv" in names
            frame = pd.read_csv(io.BytesIO(archive.read(f"{table}.csv")))
            assert len(frame) == expected


def test_single_table_csv_export(service, restaurant_saved) -> None:
    saved, _schema, outcome = restaurant_saved
    dataset = service.require_dataset(saved.meta.dataset_id)

    data = service.export_table_csv(dataset, "customers")
    frame = pd.read_csv(io.BytesIO(data))
    assert len(frame) == outcome.row_counts["customers"]


# --------------------------------------------------------------------------- #
# Privileges
# --------------------------------------------------------------------------- #


def test_the_readonly_role_can_read_a_dataset_but_not_write(
    container, settings, restaurant_saved
) -> None:
    saved, _schema, _outcome = restaurant_saved
    url = (
        f"postgresql+psycopg://{settings.postgres_ro_user}:"
        f"{settings.postgres_ro_password.get_secret_value()}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )
    readonly = sqlalchemy.create_engine(url)

    try:
        with readonly.connect() as connection:
            count = connection.execute(
                text(f'SELECT count(*) FROM "{saved.meta.schema_name}"."orders"')
            ).scalar_one()
            assert count > 0

        with pytest.raises(ProgrammingError), readonly.begin() as connection:
            connection.execute(
                text(f'DELETE FROM "{saved.meta.schema_name}"."orders"')
            )

        with pytest.raises(ProgrammingError), readonly.begin() as connection:
            connection.execute(text(f"SELECT count(*) FROM {METADATA_SCHEMA}.datasets"))
    finally:
        readonly.dispose()


# --------------------------------------------------------------------------- #
# Deletion
# --------------------------------------------------------------------------- #


def test_deleting_a_dataset_removes_data_and_metadata(service, engine) -> None:
    source = load_ddl(DDL_DIR / "company_employee_schema.ddl")
    schema = parse_ddl(source)
    saved = service.persist(
        build(schema, rows=40), schema, source_ddl=source, source_filename="d.ddl", base_rows=40
    )
    dataset_id = saved.meta.dataset_id

    service.delete_dataset(dataset_id)

    assert service.get_dataset(dataset_id) is None
    assert not service.writer.schema_exists(dataset_id)

    with engine.connect() as connection:
        orphan_tables = connection.execute(
            text(f"SELECT count(*) FROM {METADATA_SCHEMA}.dataset_tables WHERE dataset_id = :id"),
            {"id": dataset_id},
        ).scalar_one()
        orphan_runs = connection.execute(
            text(
                f"SELECT count(*) FROM {METADATA_SCHEMA}.generation_runs WHERE dataset_id = :id"
            ),
            {"id": dataset_id},
        ).scalar_one()

    assert orphan_tables == 0, "dataset_tables should cascade"
    assert orphan_runs == 0, "generation_runs should cascade"
