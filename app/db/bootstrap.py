"""Create the application's metadata schema, idempotently.

``scripts/init_db.sh`` sets this up on a fresh Docker volume, but the app cannot
rely on that: a developer may point at an existing database, and tests run
against a bare container with no init script at all. So the application ensures
its own schema at startup, and every statement here is safe to run repeatedly.

Roles are only created when missing and only when the caller has the privilege
to do so — a failure there is logged, not fatal, because it just means the
read-only protection layer is unavailable rather than that the app cannot run.
"""

from __future__ import annotations

import logging

from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_settings
from app.errors import DatabaseError

logger = logging.getLogger(__name__)

METADATA_SCHEMA = "app_meta"

#: Every statement is idempotent, so bootstrap can run on each startup.
_STATEMENTS: tuple[str, ...] = (
    f"CREATE SCHEMA IF NOT EXISTS {METADATA_SCHEMA}",
    f"""
    CREATE TABLE IF NOT EXISTS {METADATA_SCHEMA}.datasets (
        dataset_id      TEXT PRIMARY KEY,
        display_name    TEXT NOT NULL,
        schema_name     TEXT NOT NULL UNIQUE,
        domain          TEXT NOT NULL DEFAULT '',
        source_filename TEXT NOT NULL DEFAULT '',
        source_ddl      TEXT NOT NULL DEFAULT '',
        normalized_ddl  TEXT NOT NULL DEFAULT '',
        source_dialect  TEXT NOT NULL DEFAULT 'unknown',
        user_prompt     TEXT NOT NULL DEFAULT '',
        parameters      JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        status          TEXT NOT NULL DEFAULT 'pending',
        error_message   TEXT,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {METADATA_SCHEMA}.dataset_tables (
        dataset_id  TEXT NOT NULL
                    REFERENCES {METADATA_SCHEMA}.datasets (dataset_id) ON DELETE CASCADE,
        table_name  TEXT NOT NULL,
        ordinal     INTEGER NOT NULL DEFAULT 0,
        row_count   INTEGER NOT NULL DEFAULT 0,
        column_meta JSONB NOT NULL DEFAULT '[]'::jsonb,
        PRIMARY KEY (dataset_id, table_name)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {METADATA_SCHEMA}.generation_runs (
        run_id            TEXT PRIMARY KEY,
        dataset_id        TEXT
                          REFERENCES {METADATA_SCHEMA}.datasets (dataset_id) ON DELETE CASCADE,
        kind              TEXT NOT NULL DEFAULT 'generate',
        request           JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        plan              JSONB,
        validation        JSONB,
        model             TEXT,
        token_usage       JSONB,
        latency_ms        INTEGER NOT NULL DEFAULT 0,
        status            TEXT NOT NULL DEFAULT 'ok',
        error_message     TEXT,
        langfuse_trace_id TEXT,
        created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {METADATA_SCHEMA}.edit_snapshots (
        snapshot_id    TEXT PRIMARY KEY,
        dataset_id     TEXT NOT NULL
                       REFERENCES {METADATA_SCHEMA}.datasets (dataset_id) ON DELETE CASCADE,
        table_name     TEXT NOT NULL,
        snapshot_table TEXT NOT NULL,
        instruction    TEXT,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {METADATA_SCHEMA}.chat_messages (
        id         BIGSERIAL PRIMARY KEY,
        dataset_id TEXT NOT NULL
                   REFERENCES {METADATA_SCHEMA}.datasets (dataset_id) ON DELETE CASCADE,
        session_id TEXT NOT NULL,
        role       TEXT NOT NULL,
        content    TEXT NOT NULL,
        sql        TEXT,
        viz_spec   JSONB,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    f"CREATE INDEX IF NOT EXISTS idx_runs_dataset "
    f"ON {METADATA_SCHEMA}.generation_runs (dataset_id)",
    f"CREATE INDEX IF NOT EXISTS idx_chat_session "
    f"ON {METADATA_SCHEMA}.chat_messages (dataset_id, session_id, id)",
)


def role_exists(engine: Engine, role: str) -> bool:
    with engine.connect() as connection:
        return bool(
            connection.execute(
                text("SELECT 1 FROM pg_roles WHERE rolname = :role"), {"role": role}
            ).scalar()
        )


def ensure_readonly_role(engine: Engine, settings: Settings | None = None) -> bool:
    """Create the read-only role if it is missing. Returns whether it now exists.

    Only useful for bare databases such as test containers; in Docker the init
    script has already done it. Failure is logged rather than raised — it costs a
    defence-in-depth layer, not the application.
    """
    settings = settings or get_settings()
    role = settings.postgres_ro_user

    if role_exists(engine, role):
        return True

    password = settings.postgres_ro_password.get_secret_value()
    try:
        with engine.begin() as connection:
            # PostgreSQL does not accept bind parameters in utility statements, so
            # CREATE ROLE has to be composed. psycopg's sql module quotes both the
            # identifier and the literal correctly; neither is user input, but
            # hand-rolled quoting around a password is not a habit worth forming.
            from psycopg import sql

            raw = connection.connection.driver_connection
            statement = sql.SQL(
                "CREATE ROLE {role} LOGIN PASSWORD {password} "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT"
            ).format(role=sql.Identifier(role), password=sql.Literal(password))
            with raw.cursor() as cursor:
                cursor.execute(statement)

            connection.execute(text(f'REVOKE ALL ON SCHEMA {METADATA_SCHEMA} FROM "{role}"'))
            connection.execute(text(f'REVOKE ALL ON SCHEMA public FROM "{role}"'))
        logger.info("Created the read-only role '%s'.", role)
        return True
    except SQLAlchemyError as exc:
        logger.warning("Could not create the read-only role '%s': %s", role, exc)
        return False


def ensure_metadata_schema(engine: Engine) -> None:
    """Create ``app_meta`` and its tables if they are not already there."""
    try:
        with engine.begin() as connection:
            for statement in _STATEMENTS:
                connection.execute(text(statement))
    except SQLAlchemyError as exc:
        raise DatabaseError(
            "Could not prepare the application's metadata schema.",
            detail=str(exc),
        ) from exc


def bootstrap(engine: Engine, settings: Settings | None = None) -> None:
    """Prepare everything the application needs. Safe to call on every startup."""
    ensure_metadata_schema(engine)
    ensure_readonly_role(engine, settings)
