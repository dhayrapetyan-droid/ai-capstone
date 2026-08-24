"""An edited dataset, loaded into a real PostgreSQL.

This is the strongest evidence that editing preserves relational validity, and it
is the same argument the project already makes about generation: ``create_dataset``
bulk-loads every row *first* and applies every primary key, unique constraint,
CHECK and foreign key *afterwards*. So a successful save is PostgreSQL itself
confirming the edited data is sound — not our validator agreeing with itself.

The rollup assertion is then made in SQL rather than in pandas, for the same
reason: it is an independent check of the cascade.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from app.config import get_settings
from app.db.engine import get_database, reset_database_cache
from app.db.service import DatasetService
from app.ddlparse import parse_ddl
from app.generation.editor import edit_dataset
from app.generation.pipeline import generate
from app.llm.fake import FakeLLMClient
from app.models.edit import EditOperation, EditOperationKind, EditPlan
from app.models.plan import NumericDistribution

from ..conftest import DDL_DIR, load_ddl

pytestmark = pytest.mark.integration

BASE_ROWS = 80


@pytest.fixture(scope="module")
def live_database():
    """Point the application's real configuration at a throwaway PostgreSQL."""
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as container:
        overrides = {
            "POSTGRES_HOST": container.get_container_host_ip(),
            "POSTGRES_PORT": str(container.get_exposed_port(5432)),
            "POSTGRES_DB": container.dbname,
            "POSTGRES_USER": container.username,
            "POSTGRES_PASSWORD": container.password,
            "POSTGRES_RO_USER": "app_ro",
            "POSTGRES_RO_PASSWORD": "readonly_secret",
        }
        previous = {key: os.environ.get(key) for key in overrides}
        os.environ.update(overrides)

        get_settings.cache_clear()
        reset_database_cache()
        DatasetService()

        yield

        get_database().dispose()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        get_settings.cache_clear()
        reset_database_cache()


def test_an_edited_dataset_loads_into_postgres(live_database) -> None:
    """Generate, save, edit, save again — and let the database judge the result."""
    source = load_ddl(DDL_DIR / "restrurants_schema.ddl")
    schema = parse_ddl(source)
    client = FakeLLMClient(is_available=False)
    service = DatasetService()

    outcome = generate(schema, base_rows=BASE_ROWS, client=client, strict=False)
    assert outcome.is_valid, outcome.report.summary()

    original = service.persist(
        outcome,
        schema,
        source_ddl=source,
        source_filename="restrurants_schema.ddl",
        instructions="the original dataset",
    )

    edit = edit_dataset(
        schema,
        outcome.frames,
        outcome.plan,
        edit_plan=EditPlan(
            operations=[
                EditOperation(
                    kind=EditOperationKind.SET_NUMERIC_RANGE,
                    table="menu",
                    column="price",
                    numeric=NumericDistribution(minimum=200.0, maximum=400.0),
                )
            ]
        ),
        base_rows=BASE_ROWS,
        client=client,
    )
    assert edit.changed == ["menu.price"]
    assert edit.recomputed == ["order_items.subtotal", "orders.total_amount"]
    assert edit.is_valid, edit.report.summary()

    # The session keeps a GenerationOutcome, so mirror what the page does.
    import dataclasses

    merged = dataclasses.replace(
        outcome,
        frames=edit.frames,
        plan=edit.plan,
        report=edit.report,
        row_counts=edit.row_counts,
    )

    saved = service.persist(
        merged,
        schema,
        source_ddl=source,
        source_filename="restrurants_schema.ddl",
        instructions="the original dataset\nRefinement 1: raise menu prices",
    )
    service.record_edit_runs(saved.meta.dataset_id, [("raise menu prices", edit)])

    # A new schema, so the original is untouched and still queryable.
    assert saved.meta.dataset_id != original.meta.dataset_id
    assert saved.meta.status.value == "ready"
    assert saved.constraint_count > 0
    assert sum(saved.row_counts.values()) == merged.total_rows

    engine = get_database().rw
    dataset = saved.meta.schema_name

    with engine.connect() as connection:
        # The edit actually landed in the database, not just in memory.
        low, high = connection.execute(
            text(f'SELECT MIN(price), MAX(price) FROM "{dataset}".menu')  # noqa: S608
        ).one()
        assert low >= 200 and high <= 400

        # The cascade holds in SQL: every line item's subtotal is its quantity
        # times the price of the menu item it points at.
        (bad_subtotals,) = connection.execute(
            text(  # noqa: S608
                f"""
                SELECT COUNT(*)
                FROM "{dataset}".order_items oi
                JOIN "{dataset}".menu m ON m.menu_id = oi.menu_id
                WHERE ABS(oi.subtotal - (oi.quantity * m.price)) > 0.01
                """
            )
        ).one()
        assert bad_subtotals == 0

        # And every order's total is the sum of its line items.
        (bad_totals,) = connection.execute(
            text(  # noqa: S608
                f"""
                SELECT COUNT(*)
                FROM "{dataset}".orders o
                LEFT JOIN (
                    SELECT order_id, SUM(subtotal) AS total
                    FROM "{dataset}".order_items
                    GROUP BY order_id
                ) s ON s.order_id = o.order_id
                WHERE ABS(o.total_amount - COALESCE(s.total, 0)) > 0.01
                """
            )
        ).one()
        assert bad_totals == 0

        # The refinement is recorded against the dataset it produced.
        rows = connection.execute(
            text(
                """
                SELECT request
                FROM app_meta.generation_runs
                WHERE dataset_id = :dataset_id AND kind = 'edit'
                """
            ),
            {"dataset_id": saved.meta.dataset_id},
        ).all()
        assert len(rows) == 1
        request = rows[0][0]
        assert request["instruction"] == "raise menu prices"
        assert request["changed"] == ["menu.price"]
        # seed + revision + the edit plan together make the edit replayable.
        assert request["revision"] == edit.revision
        assert request["seed"] == edit.seed
        assert request["edit_plan"]["operations"][0]["kind"] == "SET_NUMERIC_RANGE"


def test_the_original_dataset_is_left_intact(live_database) -> None:
    """Refining never overwrites what was already saved."""
    service = DatasetService()
    datasets = service.list_datasets()
    assert len(datasets) >= 2, "the previous test should have saved two datasets"

    engine = get_database().rw
    for meta in datasets[:2]:
        with engine.connect() as connection:
            (count,) = connection.execute(
                text(f'SELECT COUNT(*) FROM "{meta.schema_name}".menu')  # noqa: S608
            ).one()
        assert count > 0, f"{meta.dataset_id} should still be queryable"
