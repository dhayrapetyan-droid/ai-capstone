"""Database engines.

Two connection pools, deliberately separate:

``rw``  owns ``app_meta`` and every generated dataset schema. Everything the
        application does on its own behalf goes through this pool.
``ro``  a read-only role used *only* to execute Gemini-authored SQL in
        Talk-to-your-data. It is the last line of defence behind the SQL guard:
        even a query that somehow slipped past AST inspection cannot write.

The read-only pool is optional. If the ``app_ro`` role does not exist — a bare
test container, say — ``Database.readonly`` falls back to the read-write engine
and records that it did, so callers can warn rather than silently losing a layer
of protection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings, get_settings
from app.errors import DatabaseError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Database:
    """Both pools, plus whether the read-only one is genuine."""

    rw: Engine
    ro: Engine
    #: False when ``ro`` is really the read-write engine in disguise.
    readonly_is_isolated: bool = True

    def dispose(self) -> None:
        self.rw.dispose()
        if self.readonly_is_isolated:
            self.ro.dispose()

    def check(self) -> None:
        """Fail fast, with a friendly message, if the database is unreachable."""
        try:
            with self.rw.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError as exc:
            raise DatabaseError(
                "Could not connect to PostgreSQL.",
                detail=_redact(str(exc)),
            ) from exc


def _redact(message: str) -> str:
    """Connection errors echo the URL, which contains a password."""
    import re

    return re.sub(r"://([^:/@]+):([^@]*)@", r"://\1:***@", message)


def _create(url: str, *, pool_size: int, label: str) -> Engine:
    try:
        return create_engine(
            url,
            pool_size=pool_size,
            max_overflow=2,
            pool_pre_ping=True,
            future=True,
        )
    except SQLAlchemyError as exc:
        raise DatabaseError(
            f"Could not create the {label} database connection.",
            detail=_redact(str(exc)),
        ) from exc


def build_database(settings: Settings | None = None) -> Database:
    """Construct both pools. Cheap — no connection is opened here."""
    settings = settings or get_settings()

    rw = _create(settings.database_url(), pool_size=5, label="read-write")

    try:
        ro = _create(settings.database_url(readonly=True), pool_size=3, label="read-only")
        with ro.connect() as connection:
            connection.execute(text("SELECT 1"))
        return Database(rw=rw, ro=ro, readonly_is_isolated=True)
    except (SQLAlchemyError, DatabaseError) as exc:
        logger.warning(
            "The read-only role is unavailable (%s); falling back to the read-write "
            "connection. The SQL guard still applies, but the role-level protection "
            "does not.",
            type(exc).__name__,
        )
        return Database(rw=rw, ro=rw, readonly_is_isolated=False)


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Process-wide database singleton."""
    return build_database()


def reset_database_cache() -> None:
    """Drop the cached singleton. Used by tests and after a config change."""
    get_database.cache_clear()
