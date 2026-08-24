"""The dataset service: one place that owns a dataset's whole lifecycle.

Persisting a dataset is three coordinated actions — create and load a schema,
register it, and record how it was produced — and they must not drift apart. A
schema with no registry entry is invisible; a registry entry with no schema is
worse, because Talk-to-your-data would offer it and then fail.

So this module is the only thing that calls the writer and the repository
together, and it cleans up after itself if either half fails.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from sqlalchemy import Engine

from app.config import Settings, get_settings
from app.db.bootstrap import bootstrap
from app.db.engine import Database, get_database
from app.db.export import build_zip
from app.db.metadata_repo import MetadataRepository, new_run_id
from app.db.reader import DatasetReader
from app.db.writer import DatasetWriter
from app.errors import DatabaseError
from app.generation.editor import EditOutcome
from app.generation.pipeline import GenerationOutcome
from app.models.dataset import (
    ColumnMeta,
    DatasetMeta,
    DatasetStatus,
    GenerationRun,
    RunKind,
    TableMeta,
    new_dataset_id,
)
from app.models.schema import SchemaModel
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SavedDataset:
    """A dataset that is now on disk and registered."""

    meta: DatasetMeta
    row_counts: dict[str, int]
    constraint_count: int
    duration_ms: int
    #: False when the read-only role was unavailable, so no grant was made.
    readonly_granted: bool = True


def _column_metadata(
    schema: SchemaModel, outcome: GenerationOutcome, table_name: str
) -> list[ColumnMeta]:
    """Describe a table's columns, merging schema facts with the plan's semantics."""
    table = schema.table(table_name)
    if table is None:
        return []

    table_plan = outcome.plan.table(table_name)
    columns: list[ColumnMeta] = []

    for column in table.columns:
        foreign_key = table.foreign_key_for(column.name)
        column_plan = table_plan.column(column.name) if table_plan else None
        columns.append(
            ColumnMeta(
                name=column.name,
                pg_type=column.type.render_pg(),
                nullable=column.nullable,
                is_primary_key=column.is_primary_key,
                is_unique=column.is_unique,
                semantic_type=(
                    column_plan.semantic_type.value if column_plan is not None else None
                ),
                references=(
                    f"{foreign_key.ref_table}.{foreign_key.ref_columns[0]}"
                    if foreign_key
                    else None
                ),
                allowed_values=list(column.allowed_values or []),
            )
        )
    return columns


def build_dataset_meta(
    outcome: GenerationOutcome,
    schema: SchemaModel,
    *,
    source_ddl: str,
    source_filename: str = "",
    instructions: str = "",
    base_rows: int = 1000,
    seed: int = 42,
    temperature: float | None = None,
    dataset_id: str | None = None,
) -> DatasetMeta:
    """Describe a generated dataset without touching the database.

    ``persist`` uses this, and so does the UI when offering a download before the
    dataset has been saved — exports should not require a working database.
    """
    # "generic" is the heuristic planner's placeholder domain; it makes for a
    # meaningless dataset name, so prefer the uploaded filename in that case.
    domain = outcome.plan.domain if outcome.plan.domain != "generic" else ""
    dataset_id = dataset_id or new_dataset_id(domain=domain, filename=source_filename)

    stem = source_filename.rsplit(".", 1)[0].replace("_", " ").strip()
    display_name = (
        (outcome.plan.dataset_description if not outcome.planning.used_fallback else "")
        or stem
        or outcome.plan.dataset_description
        or f"Dataset {dataset_id}"
    )[:300]

    return DatasetMeta(
        dataset_id=dataset_id,
        display_name=display_name,
        schema_name=dataset_id,
        domain=outcome.plan.domain,
        source_filename=source_filename,
        source_ddl=source_ddl,
        normalized_ddl=schema.render_postgres_ddl(dataset_id),
        source_dialect=schema.source_dialect,
        user_prompt=instructions,
        parameters={
            "base_rows": base_rows,
            "seed": seed,
            "temperature": temperature,
            "model": outcome.planning.model,
            "offline_mode": outcome.planning.used_fallback,
            "repair_passes": outcome.repair_passes,
        },
        status=DatasetStatus.GENERATING,
        tables=[
            TableMeta(
                table_name=name,
                ordinal=index,
                row_count=outcome.row_counts.get(name, 0),
                columns=_column_metadata(schema, outcome, name),
            )
            for index, name in enumerate(outcome.order)
        ],
    )


def export_outcome_zip(meta: DatasetMeta, outcome: GenerationOutcome) -> bytes:
    """Build a ZIP straight from in-memory frames, with no database involved."""
    ordered = [
        (table.table_name, outcome.frames[table.table_name])
        for table in sorted(meta.tables, key=lambda t: (t.ordinal, t.table_name))
        if table.table_name in outcome.frames
    ]
    return build_zip(meta, ordered)


class DatasetService:
    """Create, list, read, export and delete datasets."""

    def __init__(
        self,
        database: Database | None = None,
        *,
        settings: Settings | None = None,
        tracer: Tracer | None = None,
        auto_bootstrap: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.database = database or get_database()
        self.tracer = tracer or get_tracer()

        if auto_bootstrap:
            bootstrap(self.database.rw, self.settings)

        self.repository = MetadataRepository(self.database.rw)
        self.writer = DatasetWriter(
            self.database.rw, readonly_role=self.settings.postgres_ro_user
        )
        self.reader = DatasetReader(self.database.rw)

    @property
    def engine(self) -> Engine:
        return self.database.rw

    # -------------------------------------------------------------- create --

    def persist(
        self,
        outcome: GenerationOutcome,
        schema: SchemaModel,
        *,
        source_ddl: str,
        source_filename: str = "",
        instructions: str = "",
        base_rows: int = 1000,
        seed: int = 42,
        temperature: float | None = None,
    ) -> SavedDataset:
        """Store a generated dataset and register it.

        Raises:
            DatabaseError: the load failed, or PostgreSQL rejected a constraint.
        """
        meta = build_dataset_meta(
            outcome,
            schema,
            source_ddl=source_ddl,
            source_filename=source_filename,
            instructions=instructions,
            base_rows=base_rows,
            seed=seed,
            temperature=temperature,
        )
        dataset_id = meta.dataset_id

        with self.tracer.span(
            "persistence", operation="persist", dataset_id=dataset_id
        ) as span:
            # Register first, so a failed load still leaves a diagnosable record.
            self.repository.save_dataset(meta)

            try:
                load = self.writer.create_dataset(dataset_id, schema, outcome.frames)
            except DatabaseError as error:
                self.repository.set_status(
                    dataset_id, DatasetStatus.FAILED, error_message=error.message
                )
                span.update(status="failed", error_message=error.message)
                raise

            meta.status = DatasetStatus.READY
            for table in meta.tables:
                table.row_count = load.row_counts.get(table.table_name, table.row_count)
            stored = self.repository.save_dataset(meta)

            self.repository.record_run(
                GenerationRun(
                    run_id=new_run_id(),
                    dataset_id=dataset_id,
                    kind=RunKind.GENERATE,
                    request={
                        "instructions": instructions,
                        "base_rows": base_rows,
                        "seed": seed,
                        "source_filename": source_filename,
                    },
                    plan=outcome.plan.model_dump(mode="json"),
                    validation={
                        "violation_count": outcome.report.count,
                        "summary": outcome.report.summary(),
                        "repair_passes": outcome.repair_passes,
                        "repair_actions": outcome.repair_actions,
                    },
                    model=outcome.planning.model,
                    token_usage=(
                        outcome.planning.usage.as_metadata()
                        if outcome.planning.usage
                        else None
                    ),
                    latency_ms=outcome.duration_ms,
                    status="ok" if outcome.is_valid else "validation_failed",
                )
            )

            span.update(
                status="ok",
                row_counts=load.total_rows,
                duration_ms=load.duration_ms,
                tables=len(meta.tables),
            )

        if not load.readonly_granted:
            logger.warning(
                "Dataset '%s' was created without a read-only grant; "
                "Talk-to-your-data will fall back to the read-write role.",
                dataset_id,
            )

        return SavedDataset(
            meta=stored,
            row_counts=load.row_counts,
            constraint_count=load.constraint_count,
            duration_ms=load.duration_ms,
            readonly_granted=load.readonly_granted,
        )

    def record_edit_runs(
        self,
        dataset_id: str,
        edits: Sequence[tuple[str, EditOutcome]],
    ) -> None:
        """Record the refinements that produced this dataset, oldest first.

        A refined dataset is saved as a *new* dataset — ``persist`` always mints a
        fresh schema — so the refinement history is what connects it back to what
        it came from. Each row stores the instruction, the structured edit plan,
        and the seed and revision, which together make the edit replayable.

        History is useful, not essential: ``record_run`` already swallows its own
        failures, so a missing metadata table cannot break a successful save.
        """
        for instruction, edit in edits:
            self.repository.record_run(
                GenerationRun(
                    run_id=new_run_id(),
                    dataset_id=dataset_id,
                    kind=RunKind.EDIT,
                    request={
                        "instruction": instruction,
                        "seed": edit.seed,
                        "revision": edit.revision,
                        "edit_plan": edit.planning.edit.model_dump(mode="json"),
                        "changed": edit.changed,
                        "recomputed": edit.recomputed,
                        "rows_changed": edit.rows_changed,
                        "rejections": [r.model_dump(mode="json") for r in edit.rejections],
                        "unexpressed": [u.model_dump(mode="json") for u in edit.unexpressed],
                        "offline_mode": edit.planning.used_fallback,
                    },
                    # The *resulting* generation plan, so this column holds the
                    # same shape as it does for a GENERATE run and the existing
                    # plan viewer renders it unchanged.
                    plan=edit.plan.model_dump(mode="json"),
                    validation={
                        "violation_count": edit.report.count,
                        "summary": edit.report.summary(),
                        "repair_passes": edit.repair_passes,
                        "repair_actions": edit.repair_actions,
                    },
                    model=edit.planning.model,
                    token_usage=(
                        edit.planning.usage.as_metadata() if edit.planning.usage else None
                    ),
                    latency_ms=edit.duration_ms,
                    status="ok" if edit.is_valid else "validation_failed",
                )
            )

    # ---------------------------------------------------------------- read --

    def list_datasets(self, limit: int = 100) -> list[DatasetMeta]:
        return self.repository.list_datasets(status=DatasetStatus.READY, limit=limit)

    def get_dataset(self, dataset_id: str) -> DatasetMeta | None:
        return self.repository.get_dataset(dataset_id)

    def require_dataset(self, dataset_id: str) -> DatasetMeta:
        dataset = self.get_dataset(dataset_id)
        if dataset is None:
            raise DatabaseError(
                f"Dataset '{dataset_id}' was not found.",
                hint="It may have been deleted. Pick another dataset.",
            )
        return dataset

    def preview(
        self, dataset: DatasetMeta, table_name: str, *, limit: int | None = None
    ) -> pd.DataFrame:
        return self.reader.preview(
            dataset, table_name, limit=limit or self.settings.preview_row_limit
        )

    def read_full_table(self, dataset: DatasetMeta, table_name: str) -> pd.DataFrame:
        return self.reader.read_table(dataset, table_name, limit=None)

    # -------------------------------------------------------------- export --

    def export_table_csv(self, dataset: DatasetMeta, table_name: str) -> bytes:
        from app.db.export import frame_to_csv

        return frame_to_csv(self.read_full_table(dataset, table_name))

    def export_zip(self, dataset: DatasetMeta) -> bytes:
        """Every table as CSV, plus both schemas and a manifest."""
        return build_zip(dataset, self.reader.iter_tables(dataset, limit=None))

    # -------------------------------------------------------------- delete --

    def delete_dataset(self, dataset_id: str) -> None:
        """Drop the schema and the registry entry, in that order.

        Dropping the data first means a failure leaves a registry row pointing at
        nothing, which ``list_datasets`` can still surface — better than an
        orphaned schema nobody knows about.
        """
        self.writer.drop_schema(dataset_id)
        self.repository.delete_dataset(dataset_id)
