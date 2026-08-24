"""Data Generation page.

Upload a DDL file, inspect the parsed schema, generate data from it, refine that
data in plain English, and save it to PostgreSQL.

Every step below renders whether or not there is a schema yet. ``disabled=`` is
for a missing *input the user supplies here* (no schema, no data). A missing
*capability* — no Vertex credentials, no database — is never a disabled button:
it raises an ``AppError`` and ``error_boundary`` renders the message and its
hint. That distinction is what keeps the offline demo fully clickable, and it is
why opening this page cold shows the whole pipeline rather than a single prompt
to upload something.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.db.service import DatasetService, build_dataset_meta
from app.ddlparse import build_dependency_graph, parse_ddl
from app.generation.editor import edit_dataset
from app.generation.pipeline import GenerationOutcome, generate
from app.generation.planner import plan_generation
from app.models.dataset import DatasetMeta
from app.models.schema import SchemaModel
from app.ui.components.edit_view import render_edit_history, render_edit_result
from app.ui.components.errors import error_boundary, render_warnings
from app.ui.components.plan_view import render_planning_result
from app.ui.components.preview import render_outcome, render_preview_placeholder

SUPPORTED_EXTENSIONS = ["sql", "ddl", "txt"]

#: How many previous versions to keep for Undo. Each entry holds a full copy of
#: every frame, so this is deliberately shallow.
MAX_UNDO = 5

#: Everything derived from a generation run. Invalidated together, always, so a
#: stale preview can never outlive the schema or plan it came from.
_RUN_STATE_KEYS = (
    "outcome",
    "dataset_meta",
    "saved",
    "edit_results",
    "outcome_history",
    # A table selection from a previous run may not exist in the next one.
    "preview_table",
    "preview_table_pending",
)

settings = get_settings()

st.title("Data Generation")
st.caption(
    "Upload a PostgreSQL or MySQL schema, describe the data you want, generate it, "
    "refine it in plain English, then save it."
)


def _reset_run_state() -> None:
    for key in _RUN_STATE_KEYS:
        st.session_state.pop(key, None)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

# The uploader comes first because it is the one required input; the page caption
# above describes the steps in this order.
uploaded = st.file_uploader(
    "Upload DDL schema",
    type=SUPPORTED_EXTENSIONS,
    help="Supported formats: SQL, DDL, TXT",
)

prompt = st.text_area(
    "Generation prompt — what the data should look like",
    key="generation_prompt",
    placeholder=(
        "Generate employees primarily from Armenia and Germany. Salaries should look "
        "realistic for software companies. Most employees should be between 25 and 45."
    ),
    height=100,
    help=(
        "Shapes the whole dataset before it is generated. Optional — without it the "
        "planner infers a domain from the schema."
    ),
)
st.caption(
    "Optional. This shapes the data *before it exists*. To change data you have "
    "already generated, use **Refine this data** further down the page."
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
    schema: SchemaModel | None,
    outcome,  # noqa: ANN001
    instructions: str,
    base_rows: int,
    temperature: float,
) -> None:
    """Persist the dataset so Talk-to-your-data can query it later.

    Renders even with nothing generated yet, with the button disabled — the save
    step is part of the flow and should be visible as such.
    """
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

    ready = outcome is not None and schema is not None
    left, right = st.columns([1, 3], vertical_alignment="center")
    with left:
        save = st.button(
            "Save dataset",
            key="save_dataset",
            type="secondary",
            width="stretch",
            disabled=not ready,
            help=None if ready else "Generate data first.",
        )
    with right:
        st.caption(
            "Each dataset gets its own PostgreSQL schema. Rows are bulk-loaded first "
            "and every constraint applied afterwards, so the database itself confirms "
            "the data is valid."
        )
        if st.session_state.get("edit_results"):
            st.caption(
                "Refined data is saved as a new dataset, and every refinement is "
                "recorded with it. Anything already saved is left untouched."
            )

    if not save or outcome is None or schema is None:
        return

    if not outcome.is_valid:
        st.error(
            "This dataset still has constraint violations, so it cannot be saved.",
            icon=":material/block:",
        )
        return

    with error_boundary(), st.spinner("Saving…"):
        service = DatasetService(settings=settings)
        saved_dataset = service.persist(
            outcome,
            schema,
            source_ddl=st.session_state.get("source_ddl", ""),
            source_filename=st.session_state.get("source_filename", ""),
            instructions=instructions,
            base_rows=base_rows,
            seed=settings.random_seed,
            temperature=temperature,
        )
        # Refinements are recorded against the dataset they produced, so a saved
        # dataset carries its own provenance.
        edits = st.session_state.get("edit_results") or []
        if edits:
            service.record_edit_runs(saved_dataset.meta.dataset_id, edits)

        st.session_state["saved"] = saved_dataset
        st.rerun()


# --------------------------------------------------------------------------- #
# Refine — the feedback loop
# --------------------------------------------------------------------------- #


def _shaping_prompt(prompt: str) -> str:
    """Everything that shaped this data, in order, for the export manifest."""
    lines = [prompt.strip()] if prompt.strip() else []
    lines += [
        f"Refinement {number}: {instruction.strip()}"
        for number, (instruction, _) in enumerate(
            st.session_state.get("edit_results") or [], start=1
        )
    ]
    return "\n".join(lines)


def _render_refine(
    schema: SchemaModel | None,
    outcome: GenerationOutcome | None,
    meta: DatasetMeta | None,
    prompt: str,
    base_rows: int,
    temperature: float,
) -> None:
    """Change the data that exists, rather than regenerating it."""
    st.divider()
    st.subheader("Refine this data")
    st.caption(
        "Describe a change to the rows that were just generated. This edits the data "
        "that already exists — it does not regenerate the dataset, and the rows you "
        "did not mention are left exactly as they are."
    )

    results = st.session_state.get("edit_results") or []
    if results:
        render_edit_result(results[-1][1], results[-1][0])
        render_edit_history(results)

    history = st.session_state.get("outcome_history") or []
    if history:
        left, right = st.columns([1, 3], vertical_alignment="center")
        with left:
            undo = st.button(
                "Undo last change",
                key="undo_edit",
                type="secondary",
                icon=":material/undo:",
                width="stretch",
            )
        with right:
            st.caption(
                f"The previous version is still in memory — {len(history)} step(s) back "
                f"available. Undo restores the data and its downloads."
            )
        if undo:
            previous_outcome, previous_meta = history[-1]
            st.session_state["outcome_history"] = history[:-1]
            st.session_state["outcome"] = previous_outcome
            st.session_state["dataset_meta"] = previous_meta
            st.session_state["edit_results"] = results[:-1]
            st.session_state.pop("saved", None)
            st.rerun()

    ready = outcome is not None and schema is not None
    with st.form("refine_form", clear_on_submit=True, border=False):
        request = st.text_area(
            "Change request — what to change in the data above",
            key="refine_instructions",
            height=90,
            placeholder=(
                "Give every order placed in December the status 'Cancelled'. "
                "Raise menu prices by about 30%."
            ),
            help=(
                "Applies to the rows already generated. Primary keys, foreign keys, "
                "rollups and unique columns are off limits: an edit that would break "
                "one is refused and reported."
            ),
        )
        left, right = st.columns([1, 3], vertical_alignment="center")
        with left:
            submitted = st.form_submit_button(
                "Apply changes",
                key="apply_changes",
                type="primary",
                width="stretch",
                disabled=not ready,
                help=(
                    None
                    if ready
                    else "Generate data first — refining edits rows that already exist."
                ),
            )
        with right:
            st.caption(
                "Gemini turns the request into a structured edit plan — never rows, "
                "never SQL. Deterministic code applies it, recomputes every column "
                "that depends on one that changed, and re-validates the whole dataset."
            )

    # Handled outside the form so a rerun is never triggered inside a container.
    if not submitted or outcome is None or schema is None:
        return

    if not request.strip():
        st.warning("Describe the change you want first.", icon=":material/edit_note:")
        return

    _apply_refinement(schema, outcome, meta, request, prompt, base_rows, temperature)


def _apply_refinement(
    schema: SchemaModel,
    outcome: GenerationOutcome,
    meta: DatasetMeta | None,
    request: str,
    prompt: str,
    base_rows: int,
    temperature: float,
) -> None:
    """One refinement round. Everything derived from the old data is refreshed."""
    with error_boundary(), st.spinner("Applying changes and re-validating…"):
        results = st.session_state.get("edit_results") or []
        result = edit_dataset(
            schema,
            outcome.frames,
            outcome.plan,
            instruction=request,
            seed=settings.random_seed,
            revision=len(results) + 1,
            base_rows=base_rows,
            settings=settings,
        )

        # The session keeps a GenerationOutcome so the preview, exports and save
        # path stay untouched. `planning` deliberately still describes how the
        # dataset was *generated*; the edit's own audit lives in edit_results.
        merged = dataclasses.replace(
            outcome,
            frames=result.frames,
            plan=result.plan,
            report=result.report,
            row_counts=result.row_counts,
            pool_keys=result.plan.pool_keys(),
            repair_passes=result.repair_passes,
            repair_actions=result.repair_actions,
            duration_ms=result.duration_ms,
        )

        # Snapshot before replacing, so Undo is a pop rather than a regeneration.
        history = [*(st.session_state.get("outcome_history") or []), (outcome, meta)]
        st.session_state["outcome_history"] = history[-MAX_UNDO:]
        st.session_state["outcome"] = merged
        st.session_state["edit_results"] = [*results, (request, result)]

        # Rebuilt so row counts, downloads and the manifest describe the edited
        # data. The id carries over, so download filenames do not churn.
        st.session_state["dataset_meta"] = build_dataset_meta(
            merged,
            schema,
            source_ddl=st.session_state.get("source_ddl", ""),
            source_filename=st.session_state.get("source_filename", ""),
            instructions=_shaping_prompt(prompt),
            base_rows=base_rows,
            seed=settings.random_seed,
            temperature=temperature,
            dataset_id=meta.dataset_id if meta is not None else None,
        )
        # A saved dataset is immutable; refined data becomes a new one.
        st.session_state.pop("saved", None)

        # The preview selectbox has already been instantiated further up this
        # run, and Streamlit refuses to have a live widget's value reassigned. So
        # the choice is parked and applied at the top of the next run, before the
        # widget exists.
        if result.tables_changed:
            st.session_state["preview_table_pending"] = result.tables_changed[0]

        # render_outcome already drew the metrics and preview from the old data
        # earlier in this run, so without a rerun the audit would sit above stale
        # rows.
        st.rerun()


if uploaded is not None:
    with error_boundary():
        source = uploaded.getvalue().decode("utf-8", errors="replace")
        if source != st.session_state.get("source_ddl"):
            # A different schema invalidates the plan and every run derived from
            # it. Without this the preview keeps showing data whose tables the
            # new schema may not even declare.
            _reset_run_state()
            st.session_state.pop("planning_result", None)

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
# Generate
# --------------------------------------------------------------------------- #

schema: SchemaModel | None = st.session_state.get("schema")
has_schema = schema is not None

st.subheader("Generate")

left, right = st.columns([1, 3], vertical_alignment="center")
with left:
    run = st.button(
        "Generate data",
        key="generate_data",
        type="primary",
        width="stretch",
        disabled=not has_schema,
        help=(
            None
            if has_schema
            else "Upload a DDL schema first — the generator fills the tables it declares."
        ),
    )
with right:
    st.caption(
        "One click runs the whole thing: Gemini plans the dataset, then deterministic "
        "code fills tables in dependency order, draws foreign keys from parent rows "
        "that already exist, and validates the result against the schema."
    )

if not has_schema:
    st.caption("Upload a schema file to begin.")

# Generating builds the plan internally (see pipeline.generate), so this step is
# genuinely optional. It lives in an expander, and says so, because two primary
# buttons in sequence read as a two-step requirement that does not exist.
with st.expander(
    "Inspect the generation plan first (optional)",
    expanded=st.session_state.get("planning_result") is not None,
):
    st.caption(
        "Generating already builds this plan internally, so this step is never "
        "required. Build it here when you want to see what Gemini decided — and "
        "every place the schema overruled it — before a single row exists."
    )
    build_plan = st.button(
        "Build generation plan",
        key="build_plan",
        type="secondary",
        disabled=not has_schema,
        help=None if has_schema else "Upload a DDL schema first.",
    )

    if build_plan and schema is not None:
        with error_boundary(), st.spinner("Planning…"):
            st.session_state["planning_result"] = plan_generation(
                schema,
                instructions=prompt,
                base_rows=int(base_rows),
                settings=settings,
            )
            _reset_run_state()
            # `expanded=` was evaluated before this click was read, so without a
            # rerun the new plan would render inside a collapsed expander.
            st.rerun()

    planning_result = st.session_state.get("planning_result")
    if planning_result is not None:
        render_planning_result(planning_result)

if run and schema is not None:
    with error_boundary(), st.spinner("Generating and validating…"):
        _reset_run_state()
        outcome = generate(
            schema,
            instructions=prompt,
            base_rows=int(base_rows),
            seed=settings.random_seed,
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
            seed=settings.random_seed,
            temperature=temperature,
        )
        st.session_state["edit_results"] = []
        st.session_state["outcome_history"] = []

st.divider()

outcome = st.session_state.get("outcome")
dataset_meta = st.session_state.get("dataset_meta")

# An edit parks the table it changed here; apply it now, while the preview's
# selectbox does not yet exist, so the preview opens on what just changed.
pending_table = st.session_state.pop("preview_table_pending", None)
if pending_table is not None and outcome is not None and pending_table in outcome.frames:
    st.session_state["preview_table"] = pending_table

if outcome is not None:
    render_outcome(outcome, dataset_meta)
else:
    render_preview_placeholder()

# Refining loops over the data just previewed, so it sits between the preview and
# the save — which is terminal, and returns early once a dataset is stored.
_render_refine(schema, outcome, dataset_meta, prompt, int(base_rows), temperature)
_render_save(schema, outcome, _shaping_prompt(prompt), int(base_rows), temperature)
