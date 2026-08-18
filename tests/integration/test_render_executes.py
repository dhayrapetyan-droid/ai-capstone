"""The normalized DDL must actually execute on a real PostgreSQL.

This is the M1 acceptance criterion that no amount of unit testing can replace:
the database is the final arbiter of whether our MySQL -> PostgreSQL translation
is correct. Marked ``integration`` because it starts a container.
"""

from __future__ import annotations

import pytest
import sqlalchemy
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from app.ddlparse import build_dependency_graph, parse_ddl
from app.models.schema import SchemaModel

from ..conftest import FIXTURE_DIR, SAMPLE_DDL_FILES, load_ddl

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as container:
        engine = sqlalchemy.create_engine(container.get_connection_url())
        yield engine
        engine.dispose()


def _execute_schema(engine, schema: SchemaModel, schema_name: str) -> None:
    """Create every table, then add every constraint, exactly as the loader will."""
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        connection.execute(text(f'CREATE SCHEMA "{schema_name}"'))

        for statement in schema.render_create_tables(schema_name).split(";\n"):
            if statement.strip():
                connection.execute(text(statement))

        foreign_keys = schema.render_foreign_keys(schema_name)
        for statement in foreign_keys.split(";\n"):
            if statement.strip():
                connection.execute(text(statement))


@pytest.mark.parametrize("ddl_path", SAMPLE_DDL_FILES, ids=lambda p: p.stem)
def test_sample_schema_ddl_executes(engine, ddl_path) -> None:
    schema = parse_ddl(load_ddl(ddl_path))
    schema_name = f"ds_{ddl_path.stem[:20]}"
    _execute_schema(engine, schema, schema_name)

    with engine.connect() as connection:
        created = {
            row[0]
            for row in connection.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = :schema"
                ),
                {"schema": schema_name},
            )
        }
    assert created == set(schema.table_names)


def test_native_postgres_ddl_executes(engine) -> None:
    schema = parse_ddl(load_ddl(FIXTURE_DIR / "postgres_native.sql"))
    _execute_schema(engine, schema, "ds_native")

    with engine.connect() as connection:
        created = {
            row[0]
            for row in connection.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'ds_native'"
                )
            )
        }
    assert created == set(schema.table_names)


def test_constraints_are_really_created(engine) -> None:
    """Foreign keys, uniques and checks must exist in the database, not just the text."""
    schema = parse_ddl(load_ddl(FIXTURE_DIR.parent.parent / "ddls" / "library_mgm_schema.ddl"))
    _execute_schema(engine, schema, "ds_constraints")

    with engine.connect() as connection:
        kinds = dict(
            connection.execute(
                text(
                    "SELECT constraint_type, count(*) FROM information_schema.table_constraints "
                    "WHERE constraint_schema = 'ds_constraints' GROUP BY constraint_type"
                )
            ).all()
        )

    assert kinds.get("FOREIGN KEY") == 10
    assert kinds.get("PRIMARY KEY") == 9
    # Six ENUM columns became CHECK ... IN (...) constraints.
    assert kinds.get("CHECK", 0) >= 6


def test_enum_check_rejects_an_invalid_value(engine) -> None:
    """The ENUM -> VARCHAR + CHECK translation must actually constrain the column."""
    schema = parse_ddl(load_ddl(FIXTURE_DIR.parent.parent / "ddls" / "restrurants_schema.ddl"))
    _execute_schema(engine, schema, "ds_enumcheck")

    with engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "ds_enumcheck"."restaurants" '
                '(name, address, city, state, cuisine_type) '
                "VALUES ('Ok', 'A', 'B', 'C', 'Italian')"
            )
        )

    with pytest.raises(sqlalchemy.exc.IntegrityError), engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "ds_enumcheck"."restaurants" '
                '(name, address, city, state, cuisine_type) '
                "VALUES ('Bad', 'A', 'B', 'C', 'Klingon')"
            )
        )


def test_rating_check_rejects_out_of_range(engine) -> None:
    schema = parse_ddl(load_ddl(FIXTURE_DIR.parent.parent / "ddls" / "company_employee_schema.ddl"))
    _execute_schema(engine, schema, "ds_rating")

    with pytest.raises(sqlalchemy.exc.IntegrityError), engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "ds_rating"."performance_reviews" '
                "(employee_id, reviewer_id, review_date, rating) "
                "VALUES (1, 2, '2024-01-01', 9)"
            )
        )


def test_identity_columns_accept_explicit_values(engine) -> None:
    """GENERATED BY DEFAULT (not ALWAYS) — the bulk loader COPYs explicit keys."""
    schema = parse_ddl(load_ddl(FIXTURE_DIR.parent.parent / "ddls" / "library_mgm_schema.ddl"))
    _execute_schema(engine, schema, "ds_identity")

    with engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "ds_identity"."authors" (author_id, first_name, last_name) '
                "VALUES (42, 'Ada', 'Lovelace')"
            )
        )
        result = connection.execute(
            text('SELECT author_id FROM "ds_identity"."authors"')
        ).scalar_one()
    assert result == 42


def test_deferred_columns_accept_null(engine) -> None:
    """Cycle-breaking relies on those foreign-key columns being nullable in practice."""
    schema = parse_ddl(load_ddl(FIXTURE_DIR.parent.parent / "ddls" / "library_mgm_schema.ddl"))
    graph = build_dependency_graph(schema)
    _execute_schema(engine, schema, "ds_deferred")

    with engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "ds_deferred"."departments" (department_id, name, manager_id) '
                "VALUES (1, 'Cataloguing', NULL)"
            )
        )
        stored = connection.execute(
            text('SELECT manager_id FROM "ds_deferred"."departments"')
        ).scalar_one()

    assert stored is None
    assert graph.is_deferred("departments", "manager_id")
