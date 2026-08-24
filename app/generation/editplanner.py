"""Turn a natural-language change request into a validated edit plan.

The mirror of :mod:`app.generation.planner`, one layer down:

    existing plan + instruction
        -> Gemini structured output   (or the built-in parser, offline)
        -> reconcile against the schema
        -> an edit guaranteed safe to apply

Two things are sent to the model, and nothing else: the columns an edit is
*allowed* to target, and how each of those columns is currently generated. The
second half matters — "make salaries 30% higher" is unanswerable without knowing
the current range. Both come from the schema and the plan, never from the rows,
so :mod:`app.generation.planner`'s "no data, ever" rule holds here too.

Only editable columns are offered. Refusals are computed before the call rather
than after it, which cuts the prompt for a nine-table schema to roughly a third
and means the model is rarely refused for asking about something it should never
have been shown.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings
from app.errors import AppError
from app.generation.editreconcile import (
    EditRejection,
    ReconciledEdit,
    editable_columns,
    reconcile_edit,
)
from app.llm.client import LLMClient, TokenUsage
from app.models.edit import (
    EditOperation,
    EditOperationKind,
    EditPlan,
    UnexpressedEdit,
)
from app.models.plan import GenerationPlan, NumericDistribution, Strategy
from app.models.schema import SchemaModel
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "llm" / "prompts" / "table_edit.md"

_OFFLINE_REASON = (
    "offline mode: the built-in parser only understands explicit "
    "table.column instructions"
)


def load_system_instruction() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


@dataclass(slots=True)
class EditPlanningResult:
    """A reconciled edit plus how it was produced. Mirrors ``PlanningResult``."""

    edit: EditPlan
    reconciliation: ReconciledEdit
    #: True when the edit came from the built-in parser rather than Gemini.
    used_fallback: bool
    fallback_reason: str | None = None
    model: str | None = None
    usage: TokenUsage | None = None
    latency_ms: int = 0

    @property
    def plan(self) -> GenerationPlan:
        """The generation plan with the edit applied and re-reconciled."""
        return self.reconciliation.plan

    @property
    def rejections(self) -> list[EditRejection]:
        return self.reconciliation.rejections

    @property
    def operations(self) -> list[EditOperation]:
        return self.reconciliation.operations


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #


def _describe_column(
    schema: SchemaModel, plan: GenerationPlan, table: str, column: str
) -> str:
    """One compact line: what the column is, and how it is currently generated."""
    table_model = schema.table(table)
    column_model = table_model.column(column) if table_model else None
    if column_model is None:
        return f"{table}.{column}"

    table_plan = plan.table(table)
    column_plan = table_plan.column(column) if table_plan else None

    parts = [f"{table}.{column}", column_model.type.render_pg()]

    if column_plan is not None:
        parts.append(str(column_plan.strategy))

        if column_plan.strategy is Strategy.CATEGORICAL and column_plan.allowed_values:
            values = ",".join(column_plan.allowed_values[:12])
            parts.append(f"[{values}]")
        elif column_plan.numeric is not None:
            numeric = column_plan.numeric
            bounds = f"{_number(numeric.minimum)}..{_number(numeric.maximum)}"
            parts.append(f"{str(numeric.kind).lower()} {bounds}")
        elif column_plan.date_min or column_plan.date_max:
            parts.append(f"{column_plan.date_min or '?'}..{column_plan.date_max or '?'}")
        elif column_plan.locale_hint:
            parts.append(f"locale {column_plan.locale_hint}")

        if column_plan.nullable_probability > 0:
            parts.append(f"null {round(column_plan.nullable_probability * 100)}%")
    elif column_model.allowed_values:
        parts.append(f"[{','.join(column_model.allowed_values[:12])}]")

    return "  ".join(parts)


def _number(value: float | None) -> str:
    if value is None:
        return "?"
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def build_user_prompt(
    schema: SchemaModel,
    plan: GenerationPlan,
    instruction: str,
    *,
    editable: dict[str, list[str]],
) -> str:
    """Assemble the request: editable columns, their current rules, the ask."""
    lines = ["## Columns you may edit", ""]
    for table, columns in editable.items():
        lines.append(f"### {table}")
        lines.extend(f"- {_describe_column(schema, plan, table, c)}" for c in columns)
        lines.append("")

    return (
        f"{chr(10).join(lines)}"
        f"## Change request\n\n"
        f"{instruction.strip()}\n\n"
        f"Describe this change as edit operations over the columns above. Put "
        f"anything you cannot express into `unexpressed`."
    )


# --------------------------------------------------------------------------- #
# Offline fallback
# --------------------------------------------------------------------------- #

_TARGET = r"([A-Za-z_][\w]*)\.([A-Za-z_][\w]*)"

_PATTERNS: list[tuple[str, EditOperationKind]] = [
    (rf"\bregenerate\s+{_TARGET}", EditOperationKind.RESAMPLE_COLUMN),
    (
        rf"\b{_TARGET}\s+between\s+(\S+)\s+and\s+(\S+)",
        EditOperationKind.SET_NUMERIC_RANGE,
    ),
    (rf"\b{_TARGET}\s+locale\s+([A-Za-z_-]+)", EditOperationKind.SET_LOCALE),
    (rf"(\d+)\s*%\s+of\s+{_TARGET}\s+(?:empty|null)", EditOperationKind.SET_NULL_RATE),
    (rf"\b{_TARGET}\s*=\s*(.+?)(?:$|[,;])", EditOperationKind.SET_CONSTANT),
]


def build_heuristic_edit_plan(
    instruction: str,
    schema: SchemaModel,
    plan: GenerationPlan,
    *,
    editable: dict[str, list[str]],
) -> EditPlan:
    """Parse the handful of instructions a regex can honestly handle.

    There is no way to understand arbitrary natural language without a model, and
    pretending otherwise would be worse than admitting it: anything unmatched is
    reported as unexpressed rather than quietly approximated. This exists so the
    whole feature is exercisable with no credentials — which is also what lets the
    test suite cover it offline.
    """
    text = instruction.strip()
    if not text:
        return EditPlan(interpretation="No instruction was given.")

    # Matched case-insensitively, but values are read back out of the original
    # text: a locale is `de_DE`, not `de_de`, and an enum value is `Cancelled`.
    operations: list[EditOperation] = []

    for pattern, kind in _PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            operation = _build_offline_operation(kind, match, schema, plan)
            if operation is not None:
                operations.append(operation)

    if not operations:
        return EditPlan(
            interpretation="The built-in parser could not turn this into an edit.",
            unexpressed=[UnexpressedEdit(request=text[:300], reason=_OFFLINE_REASON)],
        )

    return EditPlan(
        interpretation=f"Applied {len(operations)} change(s) parsed without a model.",
        operations=operations,
    )


def _build_offline_operation(
    kind: EditOperationKind,
    match: re.Match[str],
    schema: SchemaModel,
    plan: GenerationPlan,
) -> EditOperation | None:
    groups = match.groups()

    # SET_NULL_RATE puts the percentage first; every other pattern leads with the
    # table and column.
    if kind is EditOperationKind.SET_NULL_RATE:
        percent, table, column = groups[0], groups[1], groups[2]
        rest: tuple[str, ...] = ()
    else:
        table, column = groups[0], groups[1]
        percent = ""
        rest = groups[2:]

    table_model = schema.table(table)
    if table_model is None or table_model.column(column) is None:
        return None

    operation = EditOperation(
        kind=kind,
        table=table_model.name,
        column=column,
        reason="parsed offline from an explicit table.column instruction",
        user_request=match.group(0)[:300],
    )

    match kind:
        case EditOperationKind.SET_NUMERIC_RANGE:
            try:
                low, high = float(rest[0]), float(rest[1])
            except (ValueError, IndexError):
                return None
            operation.numeric = NumericDistribution(minimum=low, maximum=high)

        case EditOperationKind.SET_LOCALE:
            operation.locale_hint = rest[0]

        case EditOperationKind.SET_NULL_RATE:
            try:
                operation.null_rate = min(max(int(percent) / 100.0, 0.0), 1.0)
            except ValueError:
                return None

        case EditOperationKind.SET_CONSTANT:
            operation.constant_value = rest[0].strip().strip("'\"")

        case _:
            pass

    return operation


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def plan_edit(
    schema: SchemaModel,
    plan: GenerationPlan,
    *,
    instruction: str = "",
    edit_plan: EditPlan | None = None,
    base_rows: int = 1000,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: Tracer | None = None,
    allow_fallback: bool = True,
) -> EditPlanningResult:
    """Produce a reconciled edit, falling back to the built-in parser offline.

    Args:
        schema: the parsed schema. Only its metadata is sent to the model.
        plan: the plan that produced the data being edited.
        instruction: the user's change request.
        edit_plan: a ready-made edit. Supplying it skips the model entirely, which
            is what most tests use and what a structured offline UI would use.
        allow_fallback: when True, a Gemini failure degrades to the built-in
            parser instead of raising.

    Raises:
        AppError: only when ``allow_fallback`` is False and the model call fails.
    """
    settings = settings or get_settings()
    tracer = tracer or get_tracer()
    editable = editable_columns(schema, plan)

    if edit_plan is not None:
        reconciliation = reconcile_edit(
            edit_plan, plan, schema, base_rows=base_rows, settings=settings
        )
        return EditPlanningResult(
            edit=edit_plan, reconciliation=reconciliation, used_fallback=False
        )

    if client is None:
        from app.llm.client import build_client

        client = build_client(settings)

    with tracer.span(
        "table_edit_planning",
        operation="plan_edit",
        editable_tables=len(editable),
        editable_columns=sum(len(c) for c in editable.values()),
    ) as span:
        raw_edit, used_fallback, reason, model, usage, latency = _obtain_edit(
            schema,
            plan,
            instruction=instruction,
            editable=editable,
            client=client,
            settings=settings,
            tracer=tracer,
            allow_fallback=allow_fallback,
        )

        reconciliation = reconcile_edit(
            raw_edit, plan, schema, base_rows=base_rows, settings=settings
        )

        span.update(
            offline_mode=used_fallback,
            model=model,
            requested=len(raw_edit.operations),
            applied=len(reconciliation.operations),
            refused=len(reconciliation.rejections),
        )
        if reconciliation.was_rejected:
            span.event(
                "edit_operations_refused",
                level="WARNING",
                refused=len(reconciliation.rejections),
            )

    return EditPlanningResult(
        edit=raw_edit,
        reconciliation=reconciliation,
        used_fallback=used_fallback,
        fallback_reason=reason,
        model=model,
        usage=usage,
        latency_ms=latency,
    )


def _obtain_edit(
    schema: SchemaModel,
    plan: GenerationPlan,
    *,
    instruction: str,
    editable: dict[str, list[str]],
    client: LLMClient,
    settings: Settings,
    tracer: Tracer,
    allow_fallback: bool,
) -> tuple[EditPlan, bool, str | None, str | None, TokenUsage | None, int]:
    """Get a raw edit plan from Gemini, or from the built-in parser."""
    if not client.available:
        reason = "Vertex AI is not configured; using the built-in instruction parser."
        if not allow_fallback:
            from app.errors import VertexAuthError

            raise VertexAuthError(
                "Vertex AI is not configured, so a Gemini edit plan cannot be built."
            )
        logger.info(reason)
        fallback = build_heuristic_edit_plan(instruction, schema, plan, editable=editable)
        return fallback, True, reason, None, None, 0

    prompt = build_user_prompt(schema, plan, instruction, editable=editable)

    try:
        with tracer.generation(
            "gemini_table_edit",
            model=client.model_name,
            operation="structured_output",
            temperature=settings.precise_temperature,
        ) as span:
            response = client.structured(
                prompt=prompt,
                response_model=EditPlan,
                system_instruction=load_system_instruction(),
                temperature=settings.precise_temperature,
            )
            span.update(latency_ms=response.latency_ms, **response.usage.as_metadata())
        return (
            response.value,
            False,
            None,
            response.model,
            response.usage,
            response.latency_ms,
        )

    except AppError as error:
        if not allow_fallback:
            raise
        reason = f"Gemini edit planning failed ({error.message}); parsed offline instead."
        logger.warning(reason)
        fallback = build_heuristic_edit_plan(instruction, schema, plan, editable=editable)
        return fallback, True, reason, None, None, 0
