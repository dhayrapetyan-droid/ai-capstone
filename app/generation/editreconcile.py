"""Decide which edits are legal, apply them to the plan, then re-reconcile it.

This is to :mod:`app.generation.editor` what :mod:`app.generation.reconcile` is to
the generator: the layer that makes the model's output safe before it can touch
anything. Two jobs, in order.

**Refuse.** Some columns simply cannot be rewritten in place without breaking the
dataset — a primary key children already point at, a foreign key whose values
must remain a subset of its parent's, a rollup that *is* the sum of its children.
:func:`refusal_reason` is the single source of truth for that, and it has three
consumers: the prompt builder (never offer a refused column to the model), this
module (enforce it regardless of what the model said), and the UI (explain it).
Anything refused is recorded, never silently dropped.

**Re-reconcile.** Surviving operations are applied to a *copy* of the generation
plan as an ordinary field diff, and then the whole plan goes back through
:func:`~app.generation.reconcile.reconcile_plan`. That is the load-bearing line
of this module: an edit cannot express anything the reconciler does not already
know how to clamp, so a request for ratings from 1 to 10 comes back as 1 to 5
with a correction recorded, exactly as it would during generation.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.generation.heuristic import default_strategy
from app.generation.reconcile import PlanCorrection, reconcile_plan
from app.models.edit import (
    FILTER_ARITY,
    EditOperation,
    EditOperationKind,
    EditPlan,
    RowFilter,
)
from app.models.plan import (
    ColumnGenerationPlan,
    ForeignKeyDistribution,
    GenerationPlan,
    RelationRuleKind,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import Column, SchemaModel, Table

logger = logging.getLogger(__name__)

#: The one edit a foreign key permits: re-sample from the same parent pool with a
#: different shape. Every other kind would invent values the parent lacks.
_FK_ALLOWED = frozenset({EditOperationKind.SET_FANOUT})

#: Kinds that route through providers guaranteeing uniqueness by construction
#: (counter-suffixing), so they are safe on a unique column. A distribution-shaped
#: edit is not: it would collide, and the generator's disambiguation would then
#: rewrite values the user never mentioned.
_UNIQUE_ALLOWED = frozenset(
    {
        EditOperationKind.RESAMPLE_COLUMN,
        EditOperationKind.SET_LOCALE,
        EditOperationKind.SET_VALUE_POOL,
    }
)

#: A template column is composed from its siblings, so a direct write
#: desynchronises it from the row. Re-rolling it is fine; the cascade re-renders.
_TEMPLATE_ALLOWED = frozenset({EditOperationKind.RESAMPLE_COLUMN})

#: Kinds that describe a whole column and cannot be scoped to a subset of rows.
#: A fanout is a property of how a table's children spread across parents; the
#: rest change how a column is *interpreted*, which is not a per-row idea.
_WHOLE_COLUMN_ONLY = frozenset(
    {
        EditOperationKind.SET_FANOUT,
        EditOperationKind.SET_SEMANTIC_TYPE,
        EditOperationKind.SET_VALUE_POOL,
        EditOperationKind.SET_NULL_RATE,
    }
)

_ROW_COUNT_REFUSAL = (
    "changing the number of rows is not supported yet",
    "Adding rows means allocating new primary keys and sampling foreign keys from "
    "the current parent rows; removing rows would orphan child rows in other "
    "tables. Regenerate with a different base row count to change table sizes.",
)


class EditRejection(BaseModel):
    """One operation the schema or the plan would not permit."""

    table: str
    column: str = ""
    kind: str
    reason: str
    hint: str = ""

    def __str__(self) -> str:
        target = f"{self.table}.{self.column}" if self.column else self.table
        return f"[{self.kind}] {target}: {self.reason}"


class ReconciledEdit(BaseModel):
    """An edit that is guaranteed safe to apply, plus the audit trail."""

    #: The generation plan with the surviving operations applied *and* the whole
    #: thing put back through the reconciler.
    plan: GenerationPlan
    #: Operations that survived, in the order they were given.
    operations: list[EditOperation] = Field(default_factory=list)
    #: ``table.column`` for each surviving operation.
    targets: list[str] = Field(default_factory=list)
    rejections: list[EditRejection] = Field(default_factory=list)
    #: Corrections the reconciler made on top of the edit.
    corrections: list[PlanCorrection] = Field(default_factory=list)
    #: Pool keys the edit introduced, so only those need a Gemini round-trip.
    new_pool_keys: list[str] = Field(default_factory=list)

    @property
    def was_rejected(self) -> bool:
        return bool(self.rejections)

    @property
    def has_changes(self) -> bool:
        return bool(self.operations)


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def _aggregate_targets(plan: GenerationPlan, table: str) -> set[str]:
    """Columns of ``table`` that are rollups of a child table."""
    table_plan = plan.table(table)
    if table_plan is None:
        return set()
    return {rule.target_column.lower() for rule in table_plan.aggregate_rules}


def _derived_targets(plan: GenerationPlan, table: str) -> set[str]:
    """Columns of ``table`` computed by a DERIVED relation rule."""
    table_plan = plan.table(table)
    if table_plan is None:
        return set()
    return {
        rule.columns[0].lower()
        for rule in table_plan.relation_rules
        if rule.kind is RelationRuleKind.DERIVED and rule.columns
    }


def _in_unique_group(table: Table, plan_table: TableGenerationPlan | None, column: str) -> bool:
    lowered = column.lower()
    groups = list(table.unique_constraints)
    if plan_table is not None:
        groups += plan_table.inferred_unique
    return any(lowered in {c.lower() for c in group} for group in groups)


def refusal_reason(
    schema: SchemaModel,
    plan: GenerationPlan,
    table: str,
    column: str,
    *,
    kind: EditOperationKind | None = None,
) -> tuple[str, str] | None:
    """``(reason, hint)`` if this column may not be edited, else ``None``.

    ``kind`` narrows the answer: a foreign key refuses everything except a fanout
    change, a unique column refuses everything except the three kinds whose
    providers guarantee distinctness. Called with ``kind=None`` it answers the
    broader question "could this column ever be edited?", which is what the prompt
    builder needs.
    """
    if kind is EditOperationKind.SET_ROW_COUNT:
        reason, hint = _ROW_COUNT_REFUSAL
        return f"{reason} for '{table}'", hint

    table_model = schema.table(table)
    if table_model is None:
        return (
            f"no table named '{table}' in the schema",
            f"Available tables: {', '.join(schema.table_names)}.",
        )

    column_model = table_model.column(column)
    if column_model is None:
        return (
            f"no column named '{column}' in '{table}'",
            f"Columns in {table}: {', '.join(table_model.column_names)}.",
        )

    if column_model.is_primary_key:
        return (
            "primary keys cannot be edited",
            "Child rows point at these exact values, so rewriting them would leave "
            "dangling references. Edit a non-key column instead.",
        )

    if column_model.is_identity:
        return (
            "identity columns are generated by the database",
            "The column is declared GENERATED AS IDENTITY, so its values are not "
            "the generator's to choose.",
        )

    foreign_key = table_model.foreign_key_for(column)
    if foreign_key is not None and (kind is None or kind not in _FK_ALLOWED):
        return (
            f"'{column}' is a foreign key into {foreign_key.ref_table}",
            f"Its values have to stay a subset of {foreign_key.ref_table}."
            f"{foreign_key.ref_columns[0]}. You can change how child rows spread "
            f"across parents, but not the values themselves.",
        )

    lowered = column.lower()

    if lowered in _aggregate_targets(plan, table):
        table_plan = plan.table(table)
        rule = next(
            r
            for r in (table_plan.aggregate_rules if table_plan else [])
            if r.target_column.lower() == lowered
        )
        return (
            f"'{table}.{column}' is computed from its child rows",
            f"It is the {rule.aggregate} of {rule.child_table}.{rule.child_value_column}; "
            f"edit {rule.child_table}.{rule.child_value_column} instead and this column "
            f"is recomputed for you.",
        )

    if lowered in _derived_targets(plan, table) and kind is not EditOperationKind.RESAMPLE_COLUMN:
        table_plan = plan.table(table)
        derived = next(
            r
            for r in (table_plan.relation_rules if table_plan else [])
            if r.kind is RelationRuleKind.DERIVED and r.columns and r.columns[0].lower() == lowered
        )
        return (
            f"'{table}.{column}' is computed from other columns",
            f"It is derived from `{derived.expression}`; edit one of those inputs and this "
            f"column is recomputed for you.",
        )

    table_plan = plan.table(table)
    column_plan = table_plan.column(column) if table_plan else None

    if (
        column_plan is not None
        and column_plan.strategy is Strategy.TEMPLATE
        and (kind is None or kind not in _TEMPLATE_ALLOWED)
    ):
        return (
            f"'{table}.{column}' is composed from other columns in the same row",
            f"Its template is `{column_plan.template}`. Editing it directly would "
            f"desynchronise it from the row; edit one of the columns it reads.",
        )

    is_unique = column_model.is_unique or _in_unique_group(table_model, table_plan, column)
    if is_unique and (kind is None or kind not in _UNIQUE_ALLOWED):
        return (
            f"'{column}' must hold distinct values",
            "Reshaping its distribution would create duplicates. Regenerating it, "
            "changing its locale, or giving it a value pool are all still fine.",
        )

    if kind is EditOperationKind.SET_NULL_RATE:
        if not column_model.nullable:
            return (
                f"'{column}' is NOT NULL",
                "The schema does not allow empty values here, so a null rate would be "
                "clamped to zero and change nothing.",
            )
        if is_unique:
            return (
                f"'{column}' must hold distinct values",
                "Nulls are not introduced into unique columns, so this would change nothing.",
            )

    return None


def editable_columns(schema: SchemaModel, plan: GenerationPlan) -> dict[str, list[str]]:
    """``table -> columns an edit may target``, in schema order.

    Used to build the prompt, so the model is never offered a column it would
    only be refused for asking about. Fewer tokens and far fewer rejections.
    """
    result: dict[str, list[str]] = {}
    for table in schema.tables:
        allowed = [
            column.name
            for column in table.columns
            if refusal_reason(schema, plan, table.name, column.name) is None
        ]
        if allowed:
            result[table.name] = allowed
    return result


# --------------------------------------------------------------------------- #
# Applying an operation to the plan
# --------------------------------------------------------------------------- #


def _filter_problem(table: Table, row_filter: RowFilter) -> str | None:
    """Why this filter cannot be used, or ``None`` if it is fine.

    Filters *read* columns, so a key column is a perfectly good thing to filter
    on — only an operation's target is restricted.
    """
    if table.column(row_filter.column) is None:
        return (
            f"filter references '{row_filter.column}', which is not a column of "
            f"'{table.name}'"
        )
    expected = FILTER_ARITY[row_filter.op]
    count = len(row_filter.values)
    if expected is None:
        if count < 1:
            return f"filter {row_filter.op} on '{row_filter.column}' needs at least one value"
    elif count != expected:
        return (
            f"filter {row_filter.op} on '{row_filter.column}' needs exactly "
            f"{expected} value(s), got {count}"
        )
    return None


def apply_operation_to_column(
    operation: EditOperation,
    column_plan: ColumnGenerationPlan,
    table_plan: TableGenerationPlan,
    column: Column,
) -> None:
    """Write one operation's payload onto a column plan, in place.

    In-place mutation is the established idiom here — the reconciler and the
    heuristic planner both patch plan objects directly.

    Called twice, for different reasons. :func:`reconcile_edit` calls it on the
    stored plan for *unfiltered* operations, so the plan keeps describing the
    column it produced. The editor calls it on a throwaway copy for *filtered*
    operations: those change some rows, not the column's meaning, so the stored
    plan must keep describing the rows that were left alone.
    """
    kind = operation.kind

    if kind is EditOperationKind.SET_CATEGORICAL_WEIGHTS:
        if operation.allowed_values:
            column_plan.allowed_values = list(operation.allowed_values)
        column_plan.value_weights = list(operation.value_weights)
        column_plan.strategy = Strategy.CATEGORICAL

    elif kind is EditOperationKind.SET_NUMERIC_RANGE:
        if operation.numeric is not None:
            column_plan.numeric = operation.numeric.model_copy(deep=True)
            column_plan.strategy = Strategy.NUMERIC_DISTRIBUTION

    elif kind is EditOperationKind.SET_DATE_RANGE:
        if operation.date_min is not None:
            column_plan.date_min = operation.date_min
        if operation.date_max is not None:
            column_plan.date_max = operation.date_max
        column_plan.strategy = Strategy.DATE_RANGE

    elif kind is EditOperationKind.SET_NULL_RATE:
        if operation.null_rate is not None:
            column_plan.nullable_probability = operation.null_rate

    elif kind is EditOperationKind.SET_CONSTANT:
        column_plan.constant_value = operation.constant_value
        if column.allowed_values and operation.constant_value is not None:
            # A constant on an enum column is a categorical with one member. Said
            # as CONSTANT the reconciler would flip the strategy back — a column
            # with a fixed value set is always categorical — and the constant
            # would silently do nothing.
            column_plan.allowed_values = [operation.constant_value]
            column_plan.value_weights = [1.0]
            column_plan.strategy = Strategy.CATEGORICAL
        else:
            column_plan.strategy = Strategy.CONSTANT

    elif kind is EditOperationKind.SET_LOCALE:
        column_plan.locale_hint = operation.locale_hint

    elif kind is EditOperationKind.SET_SEMANTIC_TYPE:
        if operation.semantic_type is not None:
            column_plan.semantic_type = operation.semantic_type
            column_plan.strategy = default_strategy(operation.semantic_type, column)

    elif kind is EditOperationKind.SET_VALUE_POOL:
        column_plan.strategy = Strategy.LLM_POOL
        column_plan.pool_key = operation.pool_key or f"{operation.table}_{operation.column}".lower()
        if operation.pool_size is not None:
            column_plan.pool_size = operation.pool_size
        if operation.pool_description:
            # Feeds the pool cache key, so a changed description misses the cache
            # and a repeated identical edit hits it.
            column_plan.description = operation.pool_description

    elif kind is EditOperationKind.SET_FANOUT:
        _apply_fanout(operation, table_plan)

    elif kind is EditOperationKind.RESAMPLE_COLUMN:
        # Nothing to write: the editor gives it a fresh substream instead.
        pass

    if operation.user_request:
        column_plan.user_instruction = operation.user_request[:300]


def _apply_fanout(operation: EditOperation, table_plan: TableGenerationPlan) -> None:
    existing = next(
        (
            distribution
            for distribution in table_plan.foreign_key_distributions
            if operation.column.lower() in {c.lower() for c in distribution.columns}
        ),
        None,
    )
    if existing is None:
        existing = ForeignKeyDistribution(columns=[operation.column])
        table_plan.foreign_key_distributions.append(existing)
    if operation.fanout is not None:
        existing.kind = operation.fanout
    if operation.cover_all_parents is not None:
        existing.cover_all_parents = operation.cover_all_parents


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def reconcile_edit(
    edit: EditPlan,
    plan: GenerationPlan,
    schema: SchemaModel,
    *,
    base_rows: int = 1000,
    settings: Settings | None = None,
) -> ReconciledEdit:
    """Refuse what must be refused, apply the rest, and re-reconcile the plan.

    Every operation ends up in exactly one of ``operations`` or ``rejections`` —
    nothing is dropped in between. The caller's ``plan`` is never mutated.
    """
    edited = plan.model_copy(deep=True)

    kept: list[EditOperation] = []
    targets: list[str] = []
    rejections: list[EditRejection] = []

    def reject(operation: EditOperation, reason: str, hint: str = "") -> None:
        rejections.append(
            EditRejection(
                table=operation.table,
                column=operation.column,
                kind=str(operation.kind),
                reason=reason,
                hint=hint,
            )
        )

    for operation in edit.operations:
        table_model = schema.table(operation.table)
        if table_model is None:
            reject(
                operation,
                f"no table named '{operation.table}' in the schema",
                f"Available tables: {', '.join(schema.table_names)}.",
            )
            continue

        # Canonicalise names so later lookups and the audit trail agree with the
        # schema rather than with whatever casing the model used.
        operation = operation.model_copy(update={"table": table_model.name})

        if operation.kind is EditOperationKind.SET_ROW_COUNT:
            reason, hint = _ROW_COUNT_REFUSAL
            reject(operation, f"{reason} for '{table_model.name}'", hint)
            continue

        column_model = table_model.column(operation.column)
        if column_model is None:
            reject(
                operation,
                f"no column named '{operation.column}' in '{table_model.name}'",
                f"Columns in {table_model.name}: {', '.join(table_model.column_names)}.",
            )
            continue
        operation = operation.model_copy(update={"column": column_model.name})

        refused = refusal_reason(
            schema,
            edited,
            table_model.name,
            column_model.name,
            kind=operation.kind,
        )
        if refused is not None:
            reject(operation, *refused)
            continue

        if operation.filters and operation.kind in _WHOLE_COLUMN_ONLY:
            reject(
                operation,
                f"{operation.kind} applies to a whole column, not a subset of rows",
                "Drop the row filter, or pick an operation that can be scoped.",
            )
            continue

        problem = next(
            (p for p in (_filter_problem(table_model, f) for f in operation.filters) if p),
            None,
        )
        if problem is not None:
            reject(operation, problem, "Filters may only reference columns of the same table.")
            continue

        if operation.kind is EditOperationKind.SET_CONSTANT:
            allowed = column_model.allowed_values
            if allowed and operation.constant_value not in allowed:
                reject(
                    operation,
                    f"'{operation.constant_value}' is not one of the values "
                    f"'{column_model.name}' allows",
                    f"Allowed values: {', '.join(allowed)}.",
                )
                continue

        table_plan = edited.table(table_model.name)
        column_plan = table_plan.column(column_model.name) if table_plan else None
        if table_plan is None or column_plan is None:
            reject(
                operation,
                f"'{table_model.name}.{column_model.name}' is not in the generation plan",
                "Regenerate the dataset so the plan covers it.",
            )
            continue

        # A filtered operation changes some rows, not what the column means, so
        # the stored plan is left alone — it still has to describe the rows that
        # were not touched. The editor applies the payload to a throwaway copy.
        if not operation.filters:
            apply_operation_to_column(operation, column_plan, table_plan, column_model)

        kept.append(operation)
        targets.append(f"{table_model.name}.{column_model.name}")

    # The load-bearing line: whatever the operations made illegal, the existing
    # reconciler clamps, with a correction recorded for the UI.
    reconciliation = reconcile_plan(
        edited, schema, base_rows=base_rows, settings=settings or get_settings()
    )

    before = set(plan.pool_keys())
    new_pool_keys = [key for key in reconciliation.plan.pool_keys() if key not in before]

    if rejections:
        logger.info("Refused %d edit operation(s)", len(rejections))

    return ReconciledEdit(
        plan=reconciliation.plan,
        operations=kept,
        targets=targets,
        rejections=rejections,
        corrections=reconciliation.corrections,
        new_pool_keys=new_pool_keys,
    )
