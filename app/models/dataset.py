"""Metadata describing a persisted dataset.

Each generated dataset lives in its own PostgreSQL schema and is registered in
``app_meta``. The registry stores everything needed to explain, reproduce, or
delete a dataset later: the DDL it came from, the prompt that shaped it, the
parameters used, and per-table row counts.

Talk-to-your-data reads from this registry to know which schema it may query,
which is what keeps datasets isolated from one another.
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

#: PostgreSQL identifiers are limited to 63 bytes; leave room for the suffix.
_MAX_SLUG = 24


class DatasetStatus(StrEnum):
    PENDING = "pending"
    GENERATING = "generating"
    READY = "ready"
    FAILED = "failed"


class RunKind(StrEnum):
    GENERATE = "generate"
    EDIT = "edit"
    REPAIR = "repair"


def slugify(text: str) -> str:
    """A lowercase, identifier-safe fragment of a name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:_MAX_SLUG].strip("_")


def new_dataset_id(*, domain: str = "", filename: str = "") -> str:
    """A stable, readable, collision-resistant dataset identifier.

    Doubles as the PostgreSQL schema name, so it must be a valid identifier and
    must not start with a digit.
    """
    slug = slugify(domain) or slugify(filename.rsplit(".", 1)[0]) or "dataset"
    return f"ds_{slug}_{secrets.token_hex(4)}"


class ColumnMeta(BaseModel):
    """A generated column, as stored in the registry."""

    name: str
    pg_type: str
    nullable: bool = True
    is_primary_key: bool = False
    is_unique: bool = False
    #: What the generation plan decided this column means. Useful context for
    #: Talk-to-your-data when it writes SQL.
    semantic_type: str | None = None
    references: str | None = None  # "parent_table.parent_column"
    allowed_values: list[str] = Field(default_factory=list)


class TableMeta(BaseModel):
    table_name: str
    #: Position in the generation order; parents before children.
    ordinal: int = 0
    row_count: int = 0
    columns: list[ColumnMeta] = Field(default_factory=list)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


class DatasetMeta(BaseModel):
    """A registered dataset."""

    dataset_id: str
    display_name: str
    schema_name: str
    domain: str = ""
    source_filename: str = ""
    source_ddl: str = ""
    normalized_ddl: str = ""
    source_dialect: str = "unknown"
    user_prompt: str = ""
    #: Generation settings: base_rows, temperature, model, seed, offline flag.
    parameters: dict[str, Any] = Field(default_factory=dict)
    status: DatasetStatus = DatasetStatus.PENDING
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    tables: list[TableMeta] = Field(default_factory=list)

    @property
    def total_rows(self) -> int:
        return sum(t.row_count for t in self.tables)

    @property
    def table_names(self) -> list[str]:
        return [t.table_name for t in self.tables]

    def table(self, name: str) -> TableMeta | None:
        lowered = name.lower()
        return next((t for t in self.tables if t.table_name.lower() == lowered), None)

    def label(self) -> str:
        """One-line description for a dataset picker."""
        when = self.created_at.strftime("%Y-%m-%d %H:%M") if self.created_at else "unknown"
        return (
            f"{self.display_name} — {len(self.tables)} tables, "
            f"{self.total_rows:,} rows ({when})"
        )


class GenerationRun(BaseModel):
    """One traced operation against a dataset, for history and observability."""

    run_id: str
    dataset_id: str | None = None
    kind: RunKind = RunKind.GENERATE
    #: The request that triggered it: prompt, parameters, target table.
    request: dict[str, Any] = Field(default_factory=dict)
    #: The plan Gemini produced, stored verbatim so a run can be explained later.
    plan: dict[str, Any] | None = None
    #: Violations found and repairs applied.
    validation: dict[str, Any] | None = None
    model: str | None = None
    token_usage: dict[str, int] | None = None
    latency_ms: int = 0
    status: str = "ok"
    error_message: str | None = None
    langfuse_trace_id: str | None = None
    created_at: datetime | None = None
