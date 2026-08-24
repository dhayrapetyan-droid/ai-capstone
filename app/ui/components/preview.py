"""Data preview: table selector, sample rows, and validation status.

Deliberately capped: a preview shows the first N rows, never the whole table.
Loading 1000+ rows per table into the browser is slow and tells the user nothing
extra.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.db.export import csv_filename, frame_to_csv, zip_filename
from app.db.service import export_outcome_zip
from app.generation.pipeline import GenerationOutcome
from app.models.dataset import DatasetMeta


def render_outcome(outcome: GenerationOutcome, meta: DatasetMeta | None = None) -> None:
    """Summary metrics, validation status, a per-table preview, and downloads.

    ``meta`` describes the dataset for export purposes. It does not need to have
    been saved: downloads are built from the frames already in memory.
    """
    settings = get_settings()

    columns = st.columns(4)
    columns[0].metric("Tables", len(outcome.frames))
    columns[1].metric("Rows", f"{outcome.total_rows:,}")
    columns[2].metric("Time", f"{outcome.duration_ms} ms")
    columns[3].metric(
        "Constraint violations",
        outcome.report.count,
        delta=None if outcome.is_valid else "needs attention",
        delta_color="off" if outcome.is_valid else "inverse",
    )

    if outcome.is_valid:
        st.success(
            "Every primary key, foreign key, unique constraint, CHECK and NOT NULL "
            "was verified against the schema.",
            icon=":material/verified:",
        )
    else:
        st.error(
            f"{outcome.report.count} constraint violation(s) remain: "
            f"{outcome.report.summary()}",
            icon=":material/error:",
        )
        with st.expander("Violations"):
            for violation in outcome.report.violations[:50]:
                st.write(f"- {violation}")

    if outcome.repair_actions:
        with st.expander(
            f"Repaired automatically in {outcome.repair_passes} pass(es) "
            f"({len(outcome.repair_actions)} action(s))"
        ):
            for action in outcome.repair_actions:
                st.write(f"- {action}")

    if outcome.warnings:
        with st.expander(f"Generation notes ({len(outcome.warnings)})"):
            for warning in outcome.warnings:
                st.write(f"- {warning}")

    st.subheader("Data preview")
    _render_table_preview(outcome, settings.preview_row_limit, meta)


def render_preview_placeholder() -> None:
    """The preview area, before there is anything to preview.

    Lives next to ``render_outcome`` so the two versions of "Data preview" cannot
    drift apart. The point is that a cold page shows the whole flow: the preview
    is visibly part of it, waiting for data, rather than absent.
    """
    settings = get_settings()

    st.subheader("Data preview")
    with st.container(border=True):
        st.markdown(":material/table_view: **Generated tables appear here.**")
        st.caption(
            f"Every table, row by row — capped at the first {settings.preview_row_limit} "
            "rows for speed — plus a CSV per table and a ZIP of the whole dataset, "
            "downloadable before anything is saved."
        )


def _render_table_preview(
    outcome: GenerationOutcome, limit: int, meta: DatasetMeta | None
) -> None:
    names = list(outcome.frames)
    selected = st.selectbox(
        "Table",
        names,
        key="preview_table",
        format_func=lambda name: f"{name}  ({outcome.row_counts.get(name, 0):,} rows)",
    )
    frame = outcome.frames.get(selected)
    if frame is None:
        return

    st.caption(
        f"Showing the first {min(limit, len(frame))} of {len(frame):,} rows. "
        f"Downloads contain every row."
    )
    st.dataframe(_displayable(frame.head(limit)), width="stretch", hide_index=True)

    if meta is not None:
        _render_downloads(meta, outcome, selected)


def _render_downloads(
    meta: DatasetMeta, outcome: GenerationOutcome, table_name: str
) -> None:
    """Exports are built from the in-memory frames, so they need no database."""
    left, right = st.columns(2)

    with left:
        st.download_button(
            f"Download {table_name}.csv",
            data=frame_to_csv(outcome.frames[table_name]),
            file_name=csv_filename(meta, table_name),
            mime="text/csv",
            width="stretch",
        )

    with right:
        st.download_button(
            "Download all as ZIP",
            data=export_outcome_zip(meta, outcome),
            file_name=zip_filename(meta),
            mime="application/zip",
            help="Every table as CSV, plus the original and normalized schema, and a manifest.",
            width="stretch",
        )


def _displayable(frame: pd.DataFrame) -> pd.DataFrame:
    """Streamlit's Arrow conversion rejects mixed-type object columns.

    Generated frames deliberately hold Decimals, dates, and None side by side, so
    everything is rendered as text for display only. The underlying data is
    untouched — exports and the database get the real values.
    """
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(lambda v: "" if v is None else str(v))
    return display
