"""The dataset registry: everything we know about a generated dataset.

``app_meta`` is the application's own bookkeeping, kept strictly separate from
generated data. It answers three questions:

* **What datasets exist?** — the picker in Talk-to-your-data reads this, which is
  how a conversation is confined to one dataset.
* **Where did this dataset come from?** — the original DDL, the prompt, the
  parameters, the timestamp. Enough to explain or reproduce a run.
* **What happened during generation?** — one ``generation_runs`` row per
  operation, carrying the plan, validation outcome, model and token usage.

The read-only role has no access here at all: it can read generated data and
nothing else.
"""

from __future__ import annotations

import json
import logging
import secrets
from typing import Any

from sqlalchemy import Engine, Row, text
from sqlalchemy.exc import SQLAlchemyError

from app.errors import DatabaseError
from app.models.dataset import (
    ColumnMeta,
    DatasetMeta,
    DatasetStatus,
    GenerationRun,
    RunKind,
    TableMeta,
)

logger = logging.getLogger(__name__)

SCHEMA = "app_meta"


def new_run_id() -> str:
    return f"run_{secrets.token_hex(6)}"


def _as_dict(value: Any) -> dict[str, Any]:
    """psycopg returns JSONB as a dict already; tolerate a string just in case."""
    if value is None:
        return {}
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return json.loads(value)
    return list(value)


class MetadataRepository:
    """CRUD over ``app_meta``."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # ------------------------------------------------------------ datasets --

    def save_dataset(self, dataset: DatasetMeta) -> DatasetMeta:
        """Insert or update a dataset and its tables, atomically."""
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        f"""
                        INSERT INTO {SCHEMA}.datasets (
                            dataset_id, display_name, schema_name, domain,
                            source_filename, source_ddl, normalized_ddl,
                            source_dialect, user_prompt, parameters, status,
                            error_message, updated_at
                        ) VALUES (
                            :dataset_id, :display_name, :schema_name, :domain,
                            :source_filename, :source_ddl, :normalized_ddl,
                            :source_dialect, :user_prompt, CAST(:parameters AS jsonb),
                            :status, :error_message, now()
                        )
                        ON CONFLICT (dataset_id) DO UPDATE SET
                            display_name   = EXCLUDED.display_name,
                            domain         = EXCLUDED.domain,
                            normalized_ddl = EXCLUDED.normalized_ddl,
                            user_prompt    = EXCLUDED.user_prompt,
                            parameters     = EXCLUDED.parameters,
                            status         = EXCLUDED.status,
                            error_message  = EXCLUDED.error_message,
                            updated_at     = now()
                        """
                    ),
                    {
                        "dataset_id": dataset.dataset_id,
                        "display_name": dataset.display_name,
                        "schema_name": dataset.schema_name,
                        "domain": dataset.domain,
                        "source_filename": dataset.source_filename,
                        "source_ddl": dataset.source_ddl,
                        "normalized_ddl": dataset.normalized_ddl,
                        "source_dialect": dataset.source_dialect,
                        "user_prompt": dataset.user_prompt,
                        "parameters": json.dumps(dataset.parameters),
                        "status": dataset.status.value,
                        "error_message": dataset.error_message,
                    },
                )

                connection.execute(
                    text(f"DELETE FROM {SCHEMA}.dataset_tables WHERE dataset_id = :id"),
                    {"id": dataset.dataset_id},
                )
                for table in dataset.tables:
                    connection.execute(
                        text(
                            f"""
                            INSERT INTO {SCHEMA}.dataset_tables
                                (dataset_id, table_name, ordinal, row_count, column_meta)
                            VALUES
                                (:dataset_id, :table_name, :ordinal, :row_count,
                                 CAST(:column_meta AS jsonb))
                            """
                        ),
                        {
                            "dataset_id": dataset.dataset_id,
                            "table_name": table.table_name,
                            "ordinal": table.ordinal,
                            "row_count": table.row_count,
                            "column_meta": json.dumps(
                                [c.model_dump() for c in table.columns]
                            ),
                        },
                    )
        except SQLAlchemyError as exc:
            raise DatabaseError(
                "Could not save the dataset's metadata.", detail=str(exc)
            ) from exc

        return self.get_dataset(dataset.dataset_id) or dataset

    def get_dataset(self, dataset_id: str) -> DatasetMeta | None:
        try:
            with self.engine.connect() as connection:
                row = connection.execute(
                    text(f"SELECT * FROM {SCHEMA}.datasets WHERE dataset_id = :id"),
                    {"id": dataset_id},
                ).one_or_none()
                if row is None:
                    return None
                tables = connection.execute(
                    text(
                        f"SELECT * FROM {SCHEMA}.dataset_tables "
                        f"WHERE dataset_id = :id ORDER BY ordinal, table_name"
                    ),
                    {"id": dataset_id},
                ).all()
        except SQLAlchemyError as exc:
            raise DatabaseError("Could not read the dataset registry.", detail=str(exc)) from exc

        return self._to_dataset(row, tables)

    def list_datasets(
        self, *, status: DatasetStatus | None = DatasetStatus.READY, limit: int = 100
    ) -> list[DatasetMeta]:
        """Newest first. Defaults to only datasets that finished successfully."""
        clause = "WHERE status = :status" if status is not None else ""
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(
                    text(
                        f"SELECT * FROM {SCHEMA}.datasets {clause} "
                        f"ORDER BY created_at DESC LIMIT :limit"
                    ),
                    {"status": status.value if status else None, "limit": limit},
                ).all()

                if not rows:
                    return []

                ids = [row.dataset_id for row in rows]
                table_rows = connection.execute(
                    text(
                        f"SELECT * FROM {SCHEMA}.dataset_tables "
                        f"WHERE dataset_id = ANY(:ids) ORDER BY ordinal, table_name"
                    ),
                    {"ids": ids},
                ).all()
        except SQLAlchemyError as exc:
            raise DatabaseError("Could not list datasets.", detail=str(exc)) from exc

        grouped: dict[str, list[Row]] = {}
        for table_row in table_rows:
            grouped.setdefault(table_row.dataset_id, []).append(table_row)

        return [self._to_dataset(row, grouped.get(row.dataset_id, [])) for row in rows]

    def set_status(
        self, dataset_id: str, status: DatasetStatus, *, error_message: str | None = None
    ) -> None:
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        f"UPDATE {SCHEMA}.datasets "
                        f"SET status = :status, error_message = :error, updated_at = now() "
                        f"WHERE dataset_id = :id"
                    ),
                    {"status": status.value, "error": error_message, "id": dataset_id},
                )
        except SQLAlchemyError as exc:
            raise DatabaseError("Could not update the dataset status.", detail=str(exc)) from exc

    def delete_dataset(self, dataset_id: str) -> None:
        """Remove the registry entry. Cascades to tables, runs and messages.

        The dataset's own schema is dropped separately by the writer; the
        persistence service does both.
        """
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(f"DELETE FROM {SCHEMA}.datasets WHERE dataset_id = :id"),
                    {"id": dataset_id},
                )
        except SQLAlchemyError as exc:
            raise DatabaseError("Could not delete the dataset.", detail=str(exc)) from exc

    def dataset_exists(self, dataset_id: str) -> bool:
        with self.engine.connect() as connection:
            return bool(
                connection.execute(
                    text(f"SELECT 1 FROM {SCHEMA}.datasets WHERE dataset_id = :id"),
                    {"id": dataset_id},
                ).scalar()
            )

    # ---------------------------------------------------------------- runs --

    def record_run(self, run: GenerationRun) -> GenerationRun:
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        f"""
                        INSERT INTO {SCHEMA}.generation_runs (
                            run_id, dataset_id, kind, request, plan, validation,
                            model, token_usage, latency_ms, status, error_message,
                            langfuse_trace_id
                        ) VALUES (
                            :run_id, :dataset_id, :kind,
                            CAST(:request AS jsonb), CAST(:plan AS jsonb),
                            CAST(:validation AS jsonb), :model,
                            CAST(:token_usage AS jsonb), :latency_ms, :status,
                            :error_message, :langfuse_trace_id
                        )
                        ON CONFLICT (run_id) DO NOTHING
                        """
                    ),
                    {
                        "run_id": run.run_id,
                        "dataset_id": run.dataset_id,
                        "kind": run.kind.value,
                        "request": json.dumps(run.request),
                        "plan": json.dumps(run.plan) if run.plan is not None else None,
                        "validation": (
                            json.dumps(run.validation) if run.validation is not None else None
                        ),
                        "model": run.model,
                        "token_usage": (
                            json.dumps(run.token_usage) if run.token_usage is not None else None
                        ),
                        "latency_ms": run.latency_ms,
                        "status": run.status,
                        "error_message": run.error_message,
                        "langfuse_trace_id": run.langfuse_trace_id,
                    },
                )
        except SQLAlchemyError as exc:
            # History is useful, not essential: never fail a generation because
            # its audit row could not be written.
            logger.warning("Could not record the generation run: %s", exc)
        return run

    def list_runs(self, dataset_id: str, *, limit: int = 50) -> list[GenerationRun]:
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(
                    text(
                        f"SELECT * FROM {SCHEMA}.generation_runs "
                        f"WHERE dataset_id = :id ORDER BY created_at DESC LIMIT :limit"
                    ),
                    {"id": dataset_id, "limit": limit},
                ).all()
        except SQLAlchemyError as exc:
            raise DatabaseError("Could not read the run history.", detail=str(exc)) from exc

        return [
            GenerationRun(
                run_id=row.run_id,
                dataset_id=row.dataset_id,
                kind=RunKind(row.kind),
                request=_as_dict(row.request),
                plan=_as_dict(row.plan) or None,
                validation=_as_dict(row.validation) or None,
                model=row.model,
                token_usage=_as_dict(row.token_usage) or None,
                latency_ms=row.latency_ms,
                status=row.status,
                error_message=row.error_message,
                langfuse_trace_id=row.langfuse_trace_id,
                created_at=row.created_at,
            )
            for row in rows
        ]

    # ----------------------------------------------------------- internals --

    @staticmethod
    def _to_dataset(row: Row, table_rows: list[Row]) -> DatasetMeta:
        return DatasetMeta(
            dataset_id=row.dataset_id,
            display_name=row.display_name,
            schema_name=row.schema_name,
            domain=row.domain,
            source_filename=row.source_filename,
            source_ddl=row.source_ddl,
            normalized_ddl=row.normalized_ddl,
            source_dialect=row.source_dialect,
            user_prompt=row.user_prompt,
            parameters=_as_dict(row.parameters),
            status=DatasetStatus(row.status),
            error_message=row.error_message,
            created_at=row.created_at,
            updated_at=row.updated_at,
            tables=[
                TableMeta(
                    table_name=table_row.table_name,
                    ordinal=table_row.ordinal,
                    row_count=table_row.row_count,
                    columns=[
                        ColumnMeta.model_validate(entry)
                        for entry in _as_list(table_row.column_meta)
                    ],
                )
                for table_row in table_rows
            ],
        )
