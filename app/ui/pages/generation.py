"""Data Generation page.

Current scope (M3): upload a DDL file, inspect the parsed schema, build the
generation plan, execute it, and preview the validated result.

Persistence and CSV/ZIP export arrive in M4.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.db.service import DatasetService, build_dataset_meta
from app.ddlparse import build_dependency_graph, parse_ddl
from app.generation.pipeline import generate
from app.generation.planner import plan_generation
from app.models.schema import SchemaModel
from app.ui.components.errors import error_boundary, render_warnings
from app.ui.components.plan_view import render_planning_result
from app.ui.components.preview import render_outcome

SUPPORTED_EXTENSIONS = ["sql", "ddl", "txt"]

settings = get_settings()

st.title("Data Generation")
st.caption("Upload a PostgreSQL or MySQL schema, describe the data you want, and generate it.")

# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

prompt = st.text_area(
    "Prompt",
    placeholder=(
        "Generate employees primarily from Armenia and Germany. Salaries should look "
        "realistic for software companies. Most employees should be between 25 and 45."
    ),
    height=100,
)

uploaded = st.file_uploader(
    "Upload DDL schema",
    type=SUPPORTED_EXTENSIONS,
    help="Supported formats: SQL, DDL, TXT",
)

with st.expander("Advanced parameters"):
    left, right = st.columns(2)
    with left:
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=settings.default_temperature,
            step=0.05,
            help="Higher values make Gemini's generation plan more varied.",
        )
    with right:
        base_rows = st.number_input(
            "Rows per table (base)",
            min_value=settings.min_rows_per_table,
            max_value=settings.max_rows_per_table,
            value=settings.default_base_rows,
            step=100,
            help=(
                "Target size for the main fact tables. Gemini proposes realistic "
                "per-table ratios around this number."
            ),
        )

# --------------------------------------------------------------------------- #
# Schema inspection
# --------------------------------------------------------------------------- #


def _render_schema(schema: SchemaModel) -> None:
    graph = build_dependency_graph(schema)

    columns = st.columns(4)
    columns[0].metric("Tables", len(schema.tables))
    columns[1].metric("Columns", sum(len(t.columns) for t in schema.tables))
    columns[2].metric("Foreign keys", sum(len(t.foreign_keys) for t in schema.tables))
    columns[3].metric("Source dialect", schema.source_dialect)

    render_warnings(schema.warnings)

    if graph.has_cycles:
        st.warning(
            f"Circular foreign keys detected between "
            f"{', '.join(sorted({t for c in graph.cycles for t in c}))}. "
            f"{len(graph.deferred)} nullable foreign key(s) will be populated in a "
            f"second pass after the tables are generated.",
            icon=":material/sync_problem:",
        )

    st.subheader("Generation order")
    st.caption("Derived from the foreign-key graph; every parent is generated before its children.")
    st.code(" → ".join(graph.order), language="text")

    st.subheader("Tables")
    selected = st.selectbox("Table", schema.table_names, label_visibility="collapsed")
    table = schema.table(selected)
    if table is None:
        return

    deferred = graph.deferred_columns(table.name)
    rows = []
    for column in table.columns:
        foreign_key = table.foreign_key_for(column.name)
        rows.append(
            {
                "Column": column.name,
                "Type": column.type.render_pg(),
                "Nullable": column.nullable,
                "Key": "PK" if column.is_primary_key else ("FK" if foreign_key else ""),
                "Unique": column.is_unique,
                "References": (
                    f"{foreign_key.ref_table}.{foreign_key.ref_columns[0]}"
                    if foreign_key
                    else ""
                ),
                "Allowed values": ", ".join(column.allowed_values or []),
                "Default": column.default or "",
                "Deferred": column.name in deferred,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Normalized PostgreSQL DDL"):
        st.code(schema.render_postgres_ddl("ds_preview"), language="sql")


def _render_save(
    schema: SchemaModel,
    outcome,  # noqa: ANN001
    instructions: str,
    base_rows: int,
    temperature: float,
) -> None:
    """Persist the dataset so Talk-to-your-data can query it later."""
    st.divider()
    st.subheader("Save to database")

    saved = st.session_state.get("saved")
    if saved is not None:
        st.success(
            f"Saved as **{saved.meta.dataset_id}** — {len(saved.meta.tables)} tables, "
            f"{saved.meta.total_rows:,} rows, {saved.constraint_count} constraints "
            f"verified by PostgreSQL in {saved.duration_ms} ms.",
            icon=":material/database:",
        )
        if not saved.readonly_granted:
            st.warning(
                "The read-only role is unavailable, so queries will run as the "
                "read-write user. The SQL guard still applies.",
                icon=":material/lock_open:",
            )
        return

    left, right = st.columns([1, 3])
    with left:
        save = st.button("Save dataset", type="secondary")
    with right:
        st.caption(
            "Each dataset gets its own PostgreSQL schema. Rows are bulk-loaded first "
            "and every constraint applied afterwards, so the database itself confirms "
            "the data is valid."
        )

    if not save:
        return

    if not outcome.is_valid:
        st.error(
            "This dataset still has constraint violations, so it cannot be saved.",
            icon=":material/block:",
        )
        return

    with error_boundary(), st.spinner("Saving…"):
        service = DatasetService(settings=settings)
        st.session_state["saved"] = service.persist(
            outcome,
            schema,
            source_ddl=st.session_state.get("source_ddl", ""),
            source_filename=st.session_state.get("source_filename", ""),
            instructions=instructions,
            base_rows=base_rows,
            temperature=temperature,
        )
        st.rerun()


if uploaded is not None:
    with error_boundary():
        source = uploaded.getvalue().decode("utf-8", errors="replace")
        schema = parse_ddl(source)
        st.session_state["schema"] = schema
        st.session_state["source_ddl"] = source
        st.session_state["source_filename"] = uploaded.name

        st.success(
            f"Parsed **{uploaded.name}** — {len(schema.tables)} tables "
            f"({schema.source_dialect} dialect, normalized to PostgreSQL).",
            icon=":material/check_circle:",
        )
        _render_schema(schema)

st.divider()

# --------------------------------------------------------------------------- #
# Generation plan
# --------------------------------------------------------------------------- #

schema: SchemaModel | None = st.session_state.get("schema")

if schema is None:
    st.caption("Upload a schema file to begin.")
else:
    left, right = st.columns([1, 3])
    with left:
        build_plan = st.button("Build generation plan", type="primary")
    with right:
        st.caption(
            "Gemini turns the schema and your prompt into a structured plan. "
            "Application code then checks every claim against the schema before "
            "any data is produced."
        )

    if build_plan:
        with error_boundary(), st.spinner("Planning…"):
            st.session_state["planning_result"] = plan_generation(
                schema,
                instructions=prompt,
                base_rows=int(base_rows),
                settings=settings,
            )
            st.session_state.pop("outcome", None)

    planning_result = st.session_state.get("planning_result")
    if planning_result is not None:
        render_planning_result(planning_result)

    st.divider()

    left, right = st.columns([1, 3])
    with left:
        run = st.button("Generate data", type="primary")
    with right:
        st.caption(
            "The plan is executed by deterministic code: tables are filled in "
            "dependency order, foreign keys are drawn from parent rows that already "
            "exist, and the result is validated against the schema."
        )

    if run:
        with error_boundary(), st.spinner("Generating and validating…"):
            outcome = generate(
                schema,
                instructions=prompt,
                base_rows=int(base_rows),
                settings=settings,
                strict=False,
            )
            st.session_state["outcome"] = outcome
            st.session_state["dataset_meta"] = build_dataset_meta(
                outcome,
                schema,
                source_ddl=st.session_state.get("source_ddl", ""),
                source_filename=st.session_state.get("source_filename", ""),
                instructions=prompt,
                base_rows=int(base_rows),
                temperature=temperature,
            )
            st.session_state.pop("saved", None)

    outcome = st.session_state.get("outcome")
    if outcome is not None:
        render_outcome(outcome, st.session_state.get("dataset_meta"))
        _render_save(schema, outcome, prompt, int(base_rows), temperature)
