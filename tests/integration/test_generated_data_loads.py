"""Load generated data into a real PostgreSQL and let the database judge it.

Our validator and the generator share assumptions, so agreement between them is
weaker evidence than it looks. PostgreSQL shares none: if a foreign key dangles,
a unique value repeats, or a CHECK fails, ``ALTER TABLE ... ADD CONSTRAINT``
refuses. This is the strongest available proof that the data is relationally
valid, and it exercises the exact load path M4 will use.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
import sqlalchemy
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from app.generation.engine import generate_dataset
from app.generation.heuristic import build_heuristic_plan
from app.generation.reconcile import reconcile_plan
from app.generation.validator import validate_dataset
from app.models.schema import SchemaModel, quote_ident

from ..conftest import SAMPLE_DDL_FILES, load_ddl
from ..test_ddl_parser import parse_ddl

pytestmark = pytest.mark.integration

ROWS = 300


@pytest.fixture(scope="module")
def engine():
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as container:
        engine = sqlalchemy.create_engine(container.get_connection_url())
        yield engine
        engine.dispose()


def _literal(value: object) -> object:
    """psycopg understands these directly; only Decimal needs care in comparisons."""
    if isinstance(value, Decimal | dt.date | dt.datetime | dt.time | bool | int | float | str):
        return value
    return None if value is None else str(value)


def _load(engine, schema: SchemaModel, frames, schema_name: str) -> None:
    """Create tables, insert rows, then add constraints — the M4 load order."""
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        connection.execute(text(f'CREATE SCHEMA "{schema_name}"'))

        for statement in schema.render_create_tables(schema_name).split(";\n"):
            if statement.strip():
                connection.execute(text(statement))

        for table in schema.tables:
            frame = frames[table.name]
            if frame.empty:
                continue
            columns = ", ".join(quote_ident(c) for c in frame.columns)
            placeholders = ", ".join(f":{c}" for c in frame.columns)
            statement = text(
                f'INSERT INTO "{schema_name}".{quote_ident(table.name)} '
                f"({columns}) VALUES ({placeholders})"
            )
            rows = [
                {column: _literal(value) for column, value in record.items()}
                for record in frame.to_dict(orient="records")
            ]
            connection.execute(statement, rows)

        # The moment of truth: every constraint applied to already-loaded data.
        for statement in schema.render_foreign_keys(schema_name).split(";\n"):
            if statement.strip():
                connection.execute(text(statement))


@pytest.mark.parametrize("ddl_path", SAMPLE_DDL_FILES, ids=lambda p: p.stem)
def test_generated_data_satisfies_postgresql(engine, ddl_path) -> None:
    schema = parse_ddl(load_ddl(ddl_path))
    plan = reconcile_plan(
        build_heuristic_plan(schema, ROWS), schema, base_rows=ROWS
    ).plan
    result = generate_dataset(schema, plan, seed=42)

    assert validate_dataset(result.frames, schema, plan=plan).is_valid

    schema_name = f"gen_{ddl_path.stem[:20]}"
    _load(engine, schema, result.frames, schema_name)

    with engine.connect() as connection:
        for table in schema.tables:
            count = connection.execute(
                text(f'SELECT count(*) FROM "{schema_name}".{quote_ident(table.name)}')
            ).scalar_one()
            assert count == len(result.frames[table.name])


def test_foreign_keys_hold_in_the_database(engine, library_schema: SchemaModel) -> None:
    """Verified by the database, including the cycle-breaking deferred keys."""
    plan = reconcile_plan(
        build_heuristic_plan(library_schema, ROWS), library_schema, base_rows=ROWS
    ).plan
    result = generate_dataset(library_schema, plan, seed=42)
    _load(engine, library_schema, result.frames, "gen_library_fk")

    with engine.connect() as connection:
        # Every declared foreign key exists, so the load could not have succeeded
        # with a dangling reference.
        count = connection.execute(
            text(
                "SELECT count(*) FROM information_schema.table_constraints "
                "WHERE constraint_schema = 'gen_library_fk' "
                "AND constraint_type = 'FOREIGN KEY'"
            )
        ).scalar_one()
        assert count == 10

        orphans = connection.execute(
            text(
                'SELECT count(*) FROM "gen_library_fk"."employees" e '
                'LEFT JOIN "gen_library_fk"."library_branches" b '
                "  ON e.branch_id = b.branch_id "
                "WHERE e.branch_id IS NOT NULL AND b.branch_id IS NULL"
            )
        ).scalar_one()
        assert orphans == 0


def test_money_survives_the_round_trip(engine, restaurant_schema: SchemaModel) -> None:
    """Decimal in, identical Decimal out — no float drift through NUMERIC(10,2)."""
    plan = reconcile_plan(
        build_heuristic_plan(restaurant_schema, ROWS), restaurant_schema, base_rows=ROWS
    ).plan
    result = generate_dataset(restaurant_schema, plan, seed=42)
    _load(engine, restaurant_schema, result.frames, "gen_money")

    with engine.connect() as connection:
        stored = connection.execute(
            text('SELECT price FROM "gen_money"."menu" ORDER BY menu_id')
        ).scalars().all()

    expected = result.frames["menu"]["price"].tolist()
    assert [Decimal(str(v)) for v in stored] == [Decimal(str(v)) for v in expected]


def test_order_totals_reconcile_in_sql(engine, restaurant_schema: SchemaModel) -> None:
    """The analytical claim a professor would check: the arithmetic adds up."""
    plan = reconcile_plan(
        build_heuristic_plan(restaurant_schema, ROWS), restaurant_schema, base_rows=ROWS
    ).plan
    result = generate_dataset(restaurant_schema, plan, seed=42)
    _load(engine, restaurant_schema, result.frames, "gen_totals")

    with engine.connect() as connection:
        mismatches = connection.execute(
            text(
                """
                SELECT count(*) FROM (
                    SELECT o.order_id, o.total_amount, SUM(i.subtotal) AS computed
                    FROM "gen_totals"."orders" o
                    JOIN "gen_totals"."order_items" i ON i.order_id = o.order_id
                    GROUP BY o.order_id, o.total_amount
                    HAVING ABS(o.total_amount - SUM(i.subtotal)) > 0.01
                ) AS bad
                """
            )
        ).scalar_one()
    assert mismatches == 0


def test_an_analytical_question_returns_sensible_results(
    engine, company_schema: SchemaModel
) -> None:
    """A dry run of the Talk-to-your-data demo query, on generated data."""
    plan = reconcile_plan(
        build_heuristic_plan(company_schema, ROWS), company_schema, base_rows=ROWS
    ).plan
    result = generate_dataset(company_schema, plan, seed=42)
    _load(engine, company_schema, result.frames, "gen_analytics")

    with engine.connect() as connection:
        rows = connection.execute(
            text(
                """
                SELECT d.name, AVG(e.salary) AS avg_salary, COUNT(*) AS headcount
                FROM "gen_analytics"."employees" e
                JOIN "gen_analytics"."departments" d
                  ON d.department_id = e.department_id
                GROUP BY d.name
                ORDER BY avg_salary DESC
                LIMIT 5
                """
            )
        ).all()

    assert rows, "the join produced no rows, so the foreign keys are not usable"
    for _name, average, headcount in rows:
        assert average > 0
        assert headcount > 0
