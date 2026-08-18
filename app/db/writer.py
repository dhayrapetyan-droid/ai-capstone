"""Write a generated dataset into its own PostgreSQL schema.

The load order is deliberate and is the strongest integrity check in the project:

1. ``CREATE SCHEMA "ds_<slug>_<hex>"``
2. create tables with **columns only** — no keys, no checks, no foreign keys
3. bulk ``COPY`` every table
4. add primary keys, unique constraints and checks
5. add foreign keys
6. grant ``SELECT`` to the read-only role

Because every constraint is applied to data that is already loaded, PostgreSQL —
which shares none of the generator's assumptions — is the one deciding whether
the dataset is relationally valid. If a foreign key dangles or a unique value
repeats, step 4 or 5 fails loudly and the whole transaction rolls back.

Loading before constraining is also considerably faster: no index maintenance or
per-row trigger work during the bulk load.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.errors import DatabaseError
from app.models.schema import SchemaModel, quote_ident

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LoadResult:
    schema_name: str
    row_counts: dict[str, int] = field(default_factory=dict)
    constraint_count: int = 0
    duration_ms: int = 0
    #: False when the read-only role does not exist, so no grant was possible.
    readonly_granted: bool = True

    @property
    def total_rows(self) -> int:
        return sum(self.row_counts.values())


def adapt(value: Any) -> Any:
    """Convert a generated value into something psycopg can bind directly.

    Generated frames hold Python objects, but numpy scalars can still slip in
    through sampling, and pandas represents a missing value in several ways.
    """
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        result = float(value)
        return None if math.isnan(result) else result
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).to_pydatetime()
    if isinstance(value, str | int | float | bool | Decimal | dt.date | dt.datetime | dt.time):
        return value
    return str(value)


def _statements(block: str) -> list[str]:
    """Split rendered DDL into individual executable statements."""
    return [s.strip() for s in block.split(";\n") if s.strip()]


class DatasetWriter:
    """Creates, loads and drops dataset schemas."""

    def __init__(self, engine: Engine, *, readonly_role: str = "app_ro") -> None:
        self.engine = engine
        self.readonly_role = readonly_role

    # ----------------------------------------------------------- utilities --

    def schema_exists(self, schema_name: str) -> bool:
        with self.engine.connect() as connection:
            return bool(
                connection.execute(
                    text("SELECT 1 FROM information_schema.schemata WHERE schema_name = :name"),
                    {"name": schema_name},
                ).scalar()
            )

    def drop_schema(self, schema_name: str) -> None:
        """Remove a dataset's schema and everything in it."""
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(f"DROP SCHEMA IF EXISTS {quote_ident(schema_name)} CASCADE")
                )
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Could not remove the dataset schema '{schema_name}'.", detail=str(exc)
            ) from exc

    # ---------------------------------------------------------------- load --

    def create_dataset(
        self,
        schema_name: str,
        schema: SchemaModel,
        frames: dict[str, pd.DataFrame],
        *,
        replace: bool = False,
    ) -> LoadResult:
        """Create the schema, load the data, then constrain it.

        Raises:
            DatabaseError: the schema already exists, or a constraint was
                rejected — which means the generated data is not valid after all.
        """
        started = time.perf_counter()

        if self.schema_exists(schema_name):
            if not replace:
                raise DatabaseError(
                    f"A dataset schema named '{schema_name}' already exists.",
                    hint="Generate again to get a fresh dataset identifier.",
                )
            self.drop_schema(schema_name)

        row_counts: dict[str, int] = {}
        constraint_count = 0

        try:
            with self.engine.begin() as connection:
                connection.execute(text(f"CREATE SCHEMA {quote_ident(schema_name)}"))

                # 1. Bare tables — columns only.
                for statement in _statements(
                    schema.render_create_tables(schema_name, include_constraints=False)
                ):
                    connection.execute(text(statement))

                # 2. Bulk load.
                raw = connection.connection.driver_connection
                for table in schema.tables:
                    frame = frames.get(table.name)
                    if frame is None or frame.empty:
                        row_counts[table.name] = 0
                        continue
                    row_counts[table.name] = self._copy_table(raw, schema_name, table.name, frame)

                # 3. Keys, uniques and checks, against fully loaded data.
                for statement in schema.render_table_constraints(schema_name):
                    connection.execute(text(statement.rstrip(";")))
                    constraint_count += 1

                # 4. Foreign keys last, once every parent row exists.
                for statement in _statements(schema.render_foreign_keys(schema_name)):
                    connection.execute(text(statement))
                    constraint_count += 1

        except SQLAlchemyError as exc:
            # The transaction has rolled back; clear the schema if it survived.
            self.drop_schema(schema_name)
            raise DatabaseError(
                "PostgreSQL rejected the generated dataset.",
                detail=_constraint_detail(exc),
                hint=(
                    "This means a constraint the generator believed it satisfied was "
                    "violated. Try generating again with a different seed."
                ),
            ) from exc

        granted = self._grant_readonly(schema_name)

        return LoadResult(
            schema_name=schema_name,
            row_counts=row_counts,
            constraint_count=constraint_count,
            duration_ms=int((time.perf_counter() - started) * 1000),
            readonly_granted=granted,
        )

    def _copy_table(
        self, raw_connection: Any, schema_name: str, table_name: str, frame: pd.DataFrame
    ) -> int:
        """Bulk-load one table with COPY ... FROM STDIN."""
        columns = ", ".join(quote_ident(c) for c in frame.columns)
        target = f"{quote_ident(schema_name)}.{quote_ident(table_name)}"

        with raw_connection.cursor() as cursor, cursor.copy(
            f"COPY {target} ({columns}) FROM STDIN"
        ) as copy:
            for row in frame.itertuples(index=False, name=None):
                copy.write_row(tuple(adapt(value) for value in row))

        return len(frame)

    def _grant_readonly(self, schema_name: str) -> bool:
        """Let the read-only role read this dataset, and nothing else."""
        role = self.readonly_role
        try:
            with self.engine.begin() as connection:
                exists = connection.execute(
                    text("SELECT 1 FROM pg_roles WHERE rolname = :role"), {"role": role}
                ).scalar()
                if not exists:
                    return False
                connection.execute(
                    text(f"GRANT USAGE ON SCHEMA {quote_ident(schema_name)} TO {quote_ident(role)}")
                )
                connection.execute(
                    text(
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {quote_ident(schema_name)} "
                        f"TO {quote_ident(role)}"
                    )
                )
            return True
        except SQLAlchemyError as exc:
            logger.warning("Could not grant read access on '%s': %s", schema_name, exc)
            return False


def _constraint_detail(exc: SQLAlchemyError) -> str:
    """Pull the useful part out of a PostgreSQL integrity error."""
    original = getattr(exc, "orig", None)
    diagnostic = getattr(original, "diag", None)
    if diagnostic is not None:
        parts = [
            getattr(diagnostic, "message_primary", None),
            getattr(diagnostic, "message_detail", None),
            f"constraint: {diagnostic.constraint_name}"
            if getattr(diagnostic, "constraint_name", None)
            else None,
            f"table: {diagnostic.table_name}"
            if getattr(diagnostic, "table_name", None)
            else None,
        ]
        detail = "\n".join(p for p in parts if p)
        if detail:
            return detail
    return str(exc)[:2000]
