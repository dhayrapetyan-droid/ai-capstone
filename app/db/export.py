"""CSV and ZIP export.

Exports are built in memory and handed to Streamlit as bytes — no temporary
files, no cleanup, and nothing written to the container's filesystem.

The ZIP is deliberately self-describing. Alongside one CSV per table it carries
the original DDL, the PostgreSQL translation actually used, and a manifest
recording the prompt, parameters and row counts. Someone handed the archive can
recreate the database and see exactly how the data came to be.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable

import pandas as pd

from app.errors import ExportError
from app.models.dataset import DatasetMeta

CSV_ENCODING = "utf-8"
MANIFEST_NAME = "manifest.json"
ORIGINAL_DDL_NAME = "schema.sql"
NORMALIZED_DDL_NAME = "schema_normalized.sql"


def frame_to_csv(frame: pd.DataFrame) -> bytes:
    """One table as UTF-8 CSV bytes.

    ``na_rep=""`` keeps a NULL distinguishable from the string "nan" when the
    file is read back.
    """
    try:
        buffer = io.StringIO()
        frame.to_csv(buffer, index=False, na_rep="")
        return buffer.getvalue().encode(CSV_ENCODING)
    except Exception as exc:  # noqa: BLE001
        raise ExportError("Could not write the CSV file.", detail=str(exc)) from exc


def build_manifest(dataset: DatasetMeta, row_counts: dict[str, int]) -> bytes:
    """A machine-readable record of what this archive contains."""
    payload = {
        "dataset_id": dataset.dataset_id,
        "display_name": dataset.display_name,
        "domain": dataset.domain,
        "schema_name": dataset.schema_name,
        "source_filename": dataset.source_filename,
        "source_dialect": dataset.source_dialect,
        "user_prompt": dataset.user_prompt,
        "parameters": dataset.parameters,
        "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
        "total_rows": sum(row_counts.values()),
        "tables": [
            {
                "name": table.table_name,
                "file": f"{table.table_name}.csv",
                "rows": row_counts.get(table.table_name, table.row_count),
                "columns": [
                    {
                        "name": column.name,
                        "type": column.pg_type,
                        "nullable": column.nullable,
                        "primary_key": column.is_primary_key,
                        "unique": column.is_unique,
                        "references": column.references,
                        "semantic_type": column.semantic_type,
                    }
                    for column in table.columns
                ],
            }
            for table in sorted(dataset.tables, key=lambda t: (t.ordinal, t.table_name))
        ],
        "files": {
            "original_ddl": ORIGINAL_DDL_NAME,
            "normalized_ddl": NORMALIZED_DDL_NAME,
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode(CSV_ENCODING)


def build_zip(
    dataset: DatasetMeta,
    tables: Iterable[tuple[str, pd.DataFrame]],
) -> bytes:
    """Package a whole dataset: every table as CSV, plus schemas and a manifest."""
    buffer = io.BytesIO()
    row_counts: dict[str, int] = {}

    try:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, frame in tables:
                row_counts[name] = len(frame)
                archive.writestr(f"{name}.csv", frame_to_csv(frame))

            if dataset.source_ddl:
                archive.writestr(ORIGINAL_DDL_NAME, dataset.source_ddl)
            if dataset.normalized_ddl:
                archive.writestr(NORMALIZED_DDL_NAME, dataset.normalized_ddl)

            archive.writestr(MANIFEST_NAME, build_manifest(dataset, row_counts))
    except ExportError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExportError("Could not build the ZIP archive.", detail=str(exc)) from exc

    return buffer.getvalue()


def zip_filename(dataset: DatasetMeta) -> str:
    return f"{dataset.dataset_id}.zip"


def csv_filename(dataset: DatasetMeta, table_name: str) -> str:
    return f"{dataset.dataset_id}_{table_name}.csv"
