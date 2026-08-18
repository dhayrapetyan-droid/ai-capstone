"""Talk to your data page.

Dataset selection works now that datasets are persisted (M4). The conversation
itself — Gemini function calling over a read-only connection, the SQL guard,
streamed answers and charts — arrives in M7 and M8.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.db.service import DatasetService
from app.ui.components.errors import error_boundary

settings = get_settings()

st.title("Talk to your data")
st.caption("Ask questions about a generated dataset in natural language.")


def _render_dataset_picker() -> None:
    service = DatasetService(settings=settings)
    datasets = service.list_datasets()

    if not datasets:
        st.info(
            "No datasets yet. Generate one on the Data Generation page and save it.",
            icon=":material/dataset:",
        )
        return

    selected_id = st.selectbox(
        "Dataset",
        [d.dataset_id for d in datasets],
        format_func=lambda dataset_id: next(
            d.label() for d in datasets if d.dataset_id == dataset_id
        ),
    )
    dataset = next(d for d in datasets if d.dataset_id == selected_id)
    st.session_state["selected_dataset_id"] = dataset.dataset_id

    columns = st.columns(4)
    columns[0].metric("Tables", len(dataset.tables))
    columns[1].metric("Rows", f"{dataset.total_rows:,}")
    columns[2].metric("Dialect", dataset.source_dialect)
    columns[3].metric("Schema", dataset.schema_name)

    if dataset.user_prompt:
        st.caption(f"Generated from: “{dataset.user_prompt}”")

    st.subheader("Tables in this dataset")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Table": table.table_name,
                    "Rows": table.row_count,
                    "Columns": len(table.columns),
                    "Keys": ", ".join(
                        c.name for c in table.columns if c.is_primary_key
                    ),
                }
                for table in dataset.tables
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Preview a table"):
        table_name = st.selectbox(
            "Table", dataset.table_names, key="talk_preview_table"
        )
        frame = service.preview(dataset, table_name)
        st.dataframe(
            frame.astype(str).replace("None", ""), width="stretch", hide_index=True
        )


with error_boundary():
    _render_dataset_picker()

st.divider()
st.info(
    "Asking questions arrives in M7 and M8: Gemini will inspect the schema through "
    "function calling, write SQL that passes a read-only safety guard, and stream "
    "the answer back with a result table and a chart where one helps.",
    icon=":material/construction:",
)
