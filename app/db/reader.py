"""Read generated data back out.

Everything here is scoped to a single dataset schema and bounded by a row limit.
The preview in particular must never pull a whole table into the browser: a
thousand rows tell the user nothing that two hundred do not.

Table and column names are validated against the dataset's registered metadata
before being interpolated into SQL, so a name can never be smuggled in from user
input.
"""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.errors import DatabaseError
from app.models.dataset import DatasetMeta
from app.models.schema import quote_ident

logger = logging.getLogger(__name__)

DEFAULT_PREVIEW_LIMIT = 200


class DatasetReader:
    """Bounded reads against one dataset's schema."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def _validate(self, dataset: DatasetMeta, table_name: str) -> str:
        """Only tables this dataset actually registered may be read."""
        table = dataset.table(table_name)
        if table is None:
            raise DatabaseError(
                f"'{table_name}' is not a table in this dataset.",
                hint=f"Available tables: {', '.join(dataset.table_names)}",
            )
        return table.table_name

    def read_table(
        self,
        dataset: DatasetMeta,
        table_name: str,
        *,
        limit: int | None = DEFAULT_PREVIEW_LIMIT,
        offset: int = 0,
    ) -> pd.DataFrame:
        """Read rows from one table. ``limit=None`` reads everything, for export."""
        name = self._validate(dataset, table_name)
        target = f"{quote_ident(dataset.schema_name)}.{quote_ident(name)}"

        statement = f"SELECT * FROM {target}"
        parameters: dict[str, int] = {}
        if limit is not None:
            statement += " LIMIT :limit OFFSET :offset"
            parameters = {"limit": limit, "offset": offset}

        try:
            with self.engine.connect() as connection:
                result = connection.execute(text(statement), parameters)
                return pd.DataFrame(result.fetchall(), columns=list(result.keys()))
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Could not read '{table_name}'.", detail=str(exc)
            ) from exc

    def preview(
        self, dataset: DatasetMeta, table_name: str, *, limit: int = DEFAULT_PREVIEW_LIMIT
    ) -> pd.DataFrame:
        return self.read_table(dataset, table_name, limit=limit)

    def count_rows(self, dataset: DatasetMeta, table_name: str) -> int:
        name = self._validate(dataset, table_name)
        target = f"{quote_ident(dataset.schema_name)}.{quote_ident(name)}"
        try:
            with self.engine.connect() as connection:
                return int(
                    connection.execute(text(f"SELECT count(*) FROM {target}")).scalar_one()
                )
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Could not count rows in '{table_name}'.", detail=str(exc)
            ) from exc

    def row_counts(self, dataset: DatasetMeta) -> dict[str, int]:
        return {name: self.count_rows(dataset, name) for name in dataset.table_names}

    def sample(
        self, dataset: DatasetMeta, table_name: str, *, limit: int = 10
    ) -> list[dict]:
        """A few rows as plain dicts.

        Used to give Gemini a sense of what a table holds without sending it the
        table. Deliberately tiny.
        """
        frame = self.read_table(dataset, table_name, limit=min(limit, 50))
        return [
            {column: (None if value is None else str(value)) for column, value in row.items()}
            for row in frame.to_dict(orient="records")
        ]

    def iter_tables(
        self, dataset: DatasetMeta, *, limit: int | None = None
    ):  # noqa: ANN201
        """Yield ``(table_name, frame)`` in the dataset's generation order."""
        for table in sorted(dataset.tables, key=lambda t: (t.ordinal, t.table_name)):
            yield table.table_name, self.read_table(dataset, table.table_name, limit=limit)
