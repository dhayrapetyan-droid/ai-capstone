"""Apply a natural-language edit to an existing dataset, surgically.

The promise this module has to keep is that **untouched data comes back
byte-identical**. Regenerating the dataset with an edited plan would not do that:
the generator draws every table from one shared random stream, so changing one
column shifts the values of every column generated after it. Two things together
make locality real:

* each edited column draws from its own content-keyed substream
  (:mod:`app.generation.rng`), so it is independent of draw order;
* only the columns an edit *provably* reaches are recomputed, and reachability is
  read off the dependency graph and the plan's own rules — never guessed.

The cascade is the interesting part. Editing ``menu.price`` in the restaurant
schema also has to move ``order_items.subtotal`` (derived across a foreign key)
and then ``orders.total_amount`` (a rollup of those subtotals), because otherwise
the arithmetic stops reconciling — which is the first thing anyone checks. Two
hops, in dependency order, and nothing else in any table is written.

Afterwards the whole dataset is re-validated from the schema, exactly as after
generation, and repaired if anything slipped. An edit that leaves the data invalid
reports that; it does not raise, because the alternative is throwing away the
user's dataset.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from string import Formatter

import numpy as np
import pandas as pd

from app.config import Settings, get_settings
from app.ddlparse import build_dependency_graph
from app.ddlparse.graph import DependencyGraph
from app.generation.columns import generate_column
from app.generation.editplanner import EditPlanningResult, plan_edit
from app.generation.editreconcile import EditRejection, apply_operation_to_column
from app.generation.engine import (
    apply_templates,
    enforce_uniqueness,
    sample_parent_keys,
    set_column,
)
from app.generation.providers import ProviderContext, build_faker, resolve_locale
from app.generation.repair import repair_dataset
from app.generation.rng import column_faker_seed, column_rng, stable_key
from app.generation.rules import (
    apply_aggregate_rule,
    apply_relation_rules,
    expression_references,
)
from app.generation.validator import ValidationReport, validate_dataset
from app.generation.valuepool import generate_value_pools
from app.llm.client import LLMClient
from app.models.edit import (
    EditOperation,
    EditOperationKind,
    EditPlan,
    FilterOp,
    RowFilter,
    UnexpressedEdit,
)
from app.models.plan import (
    ColumnGenerationPlan,
    FanoutKind,
    GenerationPlan,
    RelationRuleKind,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import BaseType, Column, SchemaModel, Table
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)

#: Pseudo-column name for the substream that drives a table's relation rules.
_RULES_STREAM = "__relation_rules__"


@dataclass(slots=True)
class EditOutcome:
    """Everything a caller needs after an edit. Mirrors ``GenerationOutcome``."""

    frames: dict[str, pd.DataFrame]
    plan: GenerationPlan
    planning: EditPlanningResult
    report: ValidationReport
    pools: dict[str, list[str]] = field(default_factory=dict)
    seed: int = 42
    revision: int = 1
    #: ``table.column`` written by an operation, in application order.
    changed: list[str] = field(default_factory=list)
    #: ``table.column`` written by the cascade, in application order.
    recomputed: list[str] = field(default_factory=list)
    rows_changed: int = 0
    rejections: list[EditRejection] = field(default_factory=list)
    unexpressed: list[UnexpressedEdit] = field(default_factory=list)
    repair_passes: int = 0
    repair_actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def is_valid(self) -> bool:
        return self.report.is_valid

    @property
    def changed_anything(self) -> bool:
        return bool(self.changed)

    @property
    def row_counts(self) -> dict[str, int]:
        return {name: len(frame) for name, frame in self.frames.items()}

    @property
    def total_rows(self) -> int:
        return sum(len(frame) for frame in self.frames.values())

    @property
    def tables_changed(self) -> list[str]:
        """Tables an operation or the cascade wrote, in application order."""
        tables: list[str] = []
        for target in [*self.changed, *self.recomputed]:
            table = target.split(".", 1)[0]
            if table not in tables:
                tables.append(table)
        return tables


# --------------------------------------------------------------------------- #
# Row filters
# --------------------------------------------------------------------------- #


def _coerce(value: str, column: Column) -> object:
    """Read a filter's literal as the column's own type, so comparison works.

    Filter values arrive as strings because that is all a Gemini response schema
    can carry reliably. A string compared against a column of Decimals or dates
    matches nothing, so the literal is converted rather than the column: casting
    thousands of rows to text to compare them would be both slower and wrong at
    the boundaries.
    """
    base = column.type.base
    text = value.strip()

    if base.is_integer:
        try:
            return int(float(text))
        except ValueError:
            return text
    if base.is_numeric:
        try:
            return Decimal(text)
        except (InvalidOperation, ValueError):
            return text
    if base.is_temporal:
        parsed = pd.to_datetime(text, errors="coerce")
        return text if pd.isna(parsed) else parsed
    if base is BaseType.BOOLEAN:
        return text.lower() in {"true", "1", "yes", "y", "t"}
    return text


def _comparable(series: pd.Series, column: Column) -> pd.Series:
    """The series in a form the coerced literals can be compared against."""
    base = column.type.base
    if base.is_numeric or base.is_integer:
        return pd.to_numeric(series, errors="coerce")
    if base.is_temporal:
        return pd.to_datetime(series, errors="coerce")
    return series


def _numeric_bound(value: object) -> object:
    """Decimals do not compare against a float64 series; floats do."""
    return float(value) if isinstance(value, Decimal) else value


def build_mask(frame: pd.DataFrame, table: Table, filters: Collection[RowFilter]) -> pd.Series:
    """A boolean mask for the rows every filter accepts.

    ANDed, same-table only. A filter naming a column that is missing from the
    frame selects nothing rather than everything — silently widening an edit to
    the whole table would be the worse failure.
    """
    mask = pd.Series(True, index=frame.index)

    for row_filter in filters:
        column = table.column(row_filter.column)
        if column is None or column.name not in frame.columns:
            return pd.Series(False, index=frame.index)

        series = _comparable(frame[column.name], column)
        values = [_numeric_bound(_coerce(v, column)) for v in row_filter.values]

        match row_filter.op:
            case FilterOp.EQ:
                current = series == values[0]
            case FilterOp.NE:
                current = series != values[0]
            case FilterOp.LT:
                current = series < values[0]
            case FilterOp.LTE:
                current = series <= values[0]
            case FilterOp.GT:
                current = series > values[0]
            case FilterOp.GTE:
                current = series >= values[0]
            case FilterOp.IN:
                current = series.isin(values)
            case FilterOp.BETWEEN:
                low, high = sorted(values, key=str) if values[0] is None else values[:2]
                current = (series >= low) & (series <= high)
            case _:  # pragma: no cover - the enum is closed
                current = pd.Series(False, index=frame.index)

        mask &= current.fillna(False).astype(bool)

    return mask


# --------------------------------------------------------------------------- #
# Applying one operation
# --------------------------------------------------------------------------- #


def _effective_column_plan(
    operation: EditOperation,
    stored: ColumnGenerationPlan,
    table_plan: TableGenerationPlan,
    column: Column,
) -> ColumnGenerationPlan:
    """The plan to generate this operation's values from.

    For an unfiltered operation the stored plan already carries the change — the
    reconciler applied it. For a filtered one the stored plan deliberately does
    not, because it still has to describe the rows that were left alone, so the
    payload is applied to a throwaway copy here instead.
    """
    if not operation.filters:
        return stored
    working = stored.model_copy(deep=True)
    apply_operation_to_column(operation, working, table_plan, column)
    return working


def _generate_values(
    operation: EditOperation,
    column_plan: ColumnGenerationPlan,
    column: Column,
    count: int,
    *,
    seed: int,
    revision: int,
    pools: dict[str, list[str]],
) -> list[object]:
    stream = column_rng(
        seed=seed, table=operation.table, column=operation.column, revision=revision
    )
    faker = build_faker(
        resolve_locale(column_plan.locale_hint),
        column_faker_seed(
            seed=seed, table=operation.table, column=operation.column, revision=revision
        ),
    )
    context = ProviderContext(
        rng=stream,
        faker=faker,
        plan=column_plan,
        unique=column_plan.unique or column.is_unique or column.is_primary_key,
        max_length=column.type.max_text_length(),
    )
    return generate_column(
        plan=column_plan,
        column=column,
        n=count,
        rng=stream,
        context=context,
        pools=pools,
    )


def _apply_fanout_operation(
    operation: EditOperation,
    frames: dict[str, pd.DataFrame],
    table: Table,
    frame: pd.DataFrame,
    *,
    seed: int,
    revision: int,
) -> bool:
    """Re-sample a foreign key from its parent's *current* keys, with a new shape.

    The only edit a foreign key permits. Every value still comes from the parent
    frame, so referential integrity holds by construction rather than being
    repaired afterwards.
    """
    foreign_key = table.foreign_key_for(operation.column)
    if foreign_key is None:
        return False
    parent = frames.get(foreign_key.ref_table)
    referenced = foreign_key.ref_columns[0]
    if parent is None or referenced not in parent.columns:
        return False

    column = table.column(operation.column)
    values = sample_parent_keys(
        parent[referenced].to_numpy(),
        len(frame),
        rng=column_rng(
            seed=seed, table=operation.table, column=operation.column, revision=revision
        ),
        kind=operation.fanout or FanoutKind.UNIFORM,
        cover_all=bool(operation.cover_all_parents),
        unique=bool(column and (column.is_unique or column.is_primary_key)),
    )
    if len(values) == 0:
        return False
    set_column(frame, operation.column, values)
    return True


def _apply_null_mask(
    frame: pd.DataFrame,
    column: Column,
    column_plan: ColumnGenerationPlan,
    *,
    graph: DependencyGraph,
    table_name: str,
    seed: int,
    revision: int,
) -> None:
    """Blank optional values, mirroring the generator's own exclusions."""
    if column_plan.nullable_probability <= 0:
        return
    if not column.nullable or column.is_primary_key:
        return
    if column_plan.unique or column.is_unique:
        return
    if graph.is_deferred(table_name, column.name):
        return

    stream = column_rng(seed=seed, table=table_name, column=column.name, revision=revision + 1)
    mask = stream.random(len(frame)) < column_plan.nullable_probability
    if mask.any():
        frame.loc[mask, column.name] = None


def _write_operation(
    operation: EditOperation,
    schema: SchemaModel,
    plan: GenerationPlan,
    frames: dict[str, pd.DataFrame],
    *,
    seed: int,
    revision: int,
    pools: dict[str, list[str]],
    graph: DependencyGraph,
) -> int:
    """Apply one operation. Returns how many rows it wrote."""
    table = schema.table(operation.table)
    frame = frames.get(operation.table)
    if table is None or frame is None or frame.empty:
        return 0

    column = table.column(operation.column)
    table_plan = plan.table(operation.table)
    stored = table_plan.column(operation.column) if table_plan else None
    if column is None or table_plan is None or stored is None:
        return 0

    if operation.kind is EditOperationKind.SET_FANOUT:
        written = _apply_fanout_operation(
            operation, frames, table, frame, seed=seed, revision=revision
        )
        return len(frame) if written else 0

    column_plan = _effective_column_plan(operation, stored, table_plan, column)

    mask = (
        build_mask(frame, table, operation.filters)
        if operation.filters
        else pd.Series(True, index=frame.index)
    )
    count = int(mask.sum())
    if count == 0:
        return 0

    values = _generate_values(
        operation,
        column_plan,
        column,
        count,
        seed=seed,
        revision=revision,
        pools=pools,
    )

    if count == len(frame):
        set_column(frame, operation.column, values)
    else:
        # Splice into a copy of the whole column and write it back through
        # set_column, rather than assigning into frame.loc. A partial assignment
        # lets pandas re-infer the dtype, which silently turns an integer column
        # into float64 the moment a NULL lands in it — and a float where the
        # schema says INTEGER fails validation later, far from here.
        merged = list(frame[operation.column])
        positions = np.flatnonzero(mask.to_numpy())
        for position, value in zip(positions, values, strict=False):
            merged[position] = value
        set_column(frame, operation.column, merged)

    # Nulls are a property of the column, so they are only reapplied when the
    # whole column was rewritten. A filtered edit must not blank rows it did not
    # select, and the reconciler refuses a filtered SET_NULL_RATE outright.
    if not operation.filters:
        _apply_null_mask(
            frame,
            column,
            column_plan,
            graph=graph,
            table_name=operation.table,
            seed=seed,
            revision=revision,
        )

    return count


# --------------------------------------------------------------------------- #
# Cascade
# --------------------------------------------------------------------------- #


def _template_fields(template: str | None) -> set[str]:
    """The column names a format template substitutes, lowercased.

    Parsed with the same machinery ``str.format`` uses, so ``{first_name}`` is
    found and a literal ``{{`` is not mistaken for one.
    """
    if not template:
        return set()
    try:
        return {name.lower() for _, name, _, _ in Formatter().parse(template) if name}
    except ValueError:
        # A malformed template renders to "" at generation time; treat it as
        # reading nothing rather than failing the whole edit.
        return set()


def _rule_reads_touched(
    rule_expression: str | None,
    table_name: str,
    touched: dict[str, set[str]],
) -> bool:
    """Does this DERIVED expression read something that just changed?

    Matched on the parsed expression, not on substrings: ``price`` occurs inside
    ``unit_price``, and a substring test would recompute columns that read
    neither.
    """
    if not rule_expression:
        return False
    local, parents = expression_references(rule_expression)
    if local & touched.get(table_name, set()):
        return True
    return any(column in touched.get(parent, set()) for parent, column in parents)


def _cascade_table(
    table: Table,
    table_plan: TableGenerationPlan,
    frames: dict[str, pd.DataFrame],
    schema: SchemaModel,
    touched: dict[str, set[str]],
    *,
    seed: int,
    revision: int,
) -> tuple[list[str], list[str]]:
    """Re-derive everything in one table that depends on what changed.

    Templates, then relation rules, then uniqueness — the same order the
    generator uses, because a rule can write a value that then has to be made
    unique.
    """
    frame = frames[table.name]
    local = touched.setdefault(table.name, set())
    recomputed: list[str] = []
    warnings: list[str] = []

    # 1. Templates that read a changed column.
    stale_templates = [
        column_plan.column
        for column_plan in table_plan.columns
        if column_plan.strategy is Strategy.TEMPLATE
        and _template_fields(column_plan.template) & local
    ]
    if stale_templates:
        for written in apply_templates(frame, table, table_plan, only=stale_templates):
            local.add(written.lower())
            recomputed.append(f"{table.name}.{written}")

    # 2 and 3. Relation rules whose inputs moved, applied together in plan order.
    stale_rules = []
    for rule in table_plan.relation_rules:
        if not rule.columns:
            continue
        if rule.kind is RelationRuleKind.DERIVED:
            if _rule_reads_touched(rule.expression, table.name, touched):
                stale_rules.append(rule)
        elif {c.lower() for c in rule.columns[1:]} & local or (
            rule.condition_column and rule.condition_column.lower() in local
        ):
            stale_rules.append(rule)

    if stale_rules:
        problems = apply_relation_rules(
            frame,
            stale_rules,
            table=table,
            schema=schema,
            frames=frames,
            rng=column_rng(seed=seed, table=table.name, column=_RULES_STREAM, revision=revision),
        )
        warnings.extend(problems)
        for rule in stale_rules:
            local.add(rule.columns[0].lower())
            recomputed.append(f"{table.name}.{rule.columns[0]}")

    # 4. Uniqueness, if anything unique moved.
    unique_names = {c.name.lower() for c in table.columns if c.is_unique or c.is_primary_key}
    for group in [*table.unique_constraints, *table_plan.inferred_unique]:
        unique_names |= {c.lower() for c in group}
    if local & unique_names:
        enforce_uniqueness(frame, table, table_plan)

    return recomputed, warnings


def _cascade_aggregates(
    schema: SchemaModel,
    plan: GenerationPlan,
    frames: dict[str, pd.DataFrame],
    graph: DependencyGraph,
    touched: dict[str, set[str]],
) -> list[str]:
    """Recompute rollups whose child values moved, children before parents.

    Iterating the dependency order in reverse means one pass normally suffices;
    the loop exists for a rollup that feeds another rollup, and is bounded by the
    table count because a longer chain would need a cycle.
    """
    recomputed: list[str] = []
    applied: set[str] = set()

    for _ in range(len(schema.tables)):
        progressed = False

        for name in reversed(graph.order):
            table = schema.table(name)
            table_plan = plan.table(name)
            if table is None or table_plan is None or not table.primary_key:
                continue
            parent_frame = frames.get(name)
            if parent_frame is None:
                continue

            for rule in table_plan.aggregate_rules:
                marker = f"{name}.{rule.target_column}"
                if marker in applied:
                    continue
                if rule.child_value_column.lower() not in touched.get(
                    rule.child_table.lower(), set()
                ):
                    continue
                child_frame = frames.get(rule.child_table)
                if child_frame is None:
                    continue

                apply_aggregate_rule(
                    parent_frame,
                    rule,
                    parent_table=table,
                    child_frame=child_frame,
                    parent_key=table.primary_key[0],
                )
                applied.add(marker)
                touched.setdefault(name, set()).add(rule.target_column.lower())
                recomputed.append(marker)
                progressed = True

        if not progressed:
            break

    return recomputed


def apply_operations(
    frames: dict[str, pd.DataFrame],
    schema: SchemaModel,
    plan: GenerationPlan,
    operations: list[EditOperation],
    *,
    seed: int,
    revision: int,
    pools: dict[str, list[str]],
    graph: DependencyGraph,
) -> tuple[list[str], list[str], list[str], int]:
    """Apply the edits and everything they imply. Mutates ``frames`` in place.

    Returns ``(changed, recomputed, warnings, rows_changed)``.
    """
    changed: list[str] = []
    warnings: list[str] = []
    touched: dict[str, set[str]] = {}
    rows_changed = 0

    # Phase 0: write what was asked for.
    for operation in operations:
        count = _write_operation(
            operation,
            schema,
            plan,
            frames,
            seed=seed,
            revision=revision,
            pools=pools,
            graph=graph,
        )
        if count == 0:
            warnings.append(
                f"{operation.target}: the edit matched no rows, so nothing changed."
            )
            continue
        changed.append(operation.target)
        rows_changed += count
        touched.setdefault(operation.table, set()).add(operation.column.lower())

    if not changed:
        return changed, [], warnings, 0

    # Phases 1-4: forward over the dependency order, parents before children, so
    # a child's derived column sees its parent's new values.
    recomputed: list[str] = []
    for name in graph.order:
        table = schema.table(name)
        table_plan = plan.table(name)
        if table is None or table_plan is None or name not in frames:
            continue
        if name not in touched and not any(
            rule.kind is RelationRuleKind.DERIVED
            and _rule_reads_touched(rule.expression, name, touched)
            for rule in table_plan.relation_rules
        ):
            continue

        table_recomputed, table_warnings = _cascade_table(
            table, table_plan, frames, schema, touched, seed=seed, revision=revision
        )
        recomputed.extend(table_recomputed)
        warnings.extend(table_warnings)

    # Phase 5: rollups, upstream.
    recomputed.extend(_cascade_aggregates(schema, plan, frames, graph, touched))

    return changed, recomputed, warnings, rows_changed


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def edit_dataset(
    schema: SchemaModel,
    frames: dict[str, pd.DataFrame],
    plan: GenerationPlan,
    *,
    instruction: str = "",
    edit_plan: EditPlan | None = None,
    seed: int = 42,
    revision: int = 1,
    pools: dict[str, list[str]] | None = None,
    base_rows: int = 1000,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: Tracer | None = None,
    graph: DependencyGraph | None = None,
    copy: bool = True,
    strict: bool = False,
) -> EditOutcome:
    """Apply a natural-language edit to an existing dataset.

    Untouched columns come back byte-identical: each edited column draws from its
    own content-keyed substream, and only the columns the edit provably reaches
    are recomputed.

    Args:
        frames: the current dataset. Every table must be present — validation
            re-checks the whole thing, and a missing table reads as a violation.
        instruction: the user's change request. Ignored if ``edit_plan`` is given.
        edit_plan: a ready-made edit, which skips the model entirely.
        revision: the dataset's edit counter. Bumping it re-rolls the same column
            differently, which is what makes "no, try that again" work.
        copy: deep-copy the frames first, so the caller keeps an undo. Default True.
        strict: raise if violations survive repair. Defaults to False, the
            opposite of generation: a failed edit should hand back the report and
            let the caller offer a revert, not destroy the dataset.
    """
    started = time.perf_counter()
    settings = settings or get_settings()
    tracer = tracer or get_tracer()
    graph = graph or build_dependency_graph(schema)
    pools = dict(pools or {})

    with tracer.span(
        "table_edit",
        operation="edit_dataset",
        revision=revision,
        tables=len(frames),
    ) as span:
        planning = plan_edit(
            schema,
            plan,
            instruction=instruction,
            edit_plan=edit_plan,
            base_rows=base_rows,
            client=client,
            settings=settings,
            tracer=tracer,
        )
        edited_plan = planning.plan

        # Only the pools the edit introduced. Merged, never replaced: dropping a
        # pool an untouched column still uses would send it silently back to
        # Faker, changing data nobody asked about.
        if planning.reconciliation.new_pool_keys:
            fresh = generate_value_pools(
                edited_plan,
                schema,
                client=client,
                settings=settings,
                tracer=tracer,
                only_keys=planning.reconciliation.new_pool_keys,
            )
            pools.update(fresh)

        working = (
            {name: frame.copy(deep=True) for name, frame in frames.items()}
            if copy
            else frames
        )

        changed, recomputed, warnings, rows_changed = apply_operations(
            working,
            schema,
            edited_plan,
            planning.reconciliation.operations,
            seed=seed,
            revision=revision,
            pools=pools,
            graph=graph,
        )

        if planning.reconciliation.new_pool_keys and not pools:
            warnings.append(
                "Gemini is unavailable, so the new value pool fell back to Faker: the "
                "column was regenerated, but not with domain-specific values."
            )

        report = validate_dataset(
            working,
            schema,
            plan=edited_plan,
            expected_row_counts={name: len(frame) for name, frame in working.items()},
        )

        repair_passes = 0
        repair_actions: list[str] = []
        if not report.is_valid:
            repaired = repair_dataset(
                working,
                schema,
                edited_plan,
                report=report,
                seed=stable_key("edit", str(revision)) % (2**32),
            )
            working = repaired.frames
            report = repaired.report
            repair_passes = repaired.passes
            repair_actions = repaired.actions

        span.update(
            changed=len(changed),
            recomputed=len(recomputed),
            refused=len(planning.rejections),
            rows_changed=rows_changed,
            violation_count=report.count,
            offline_mode=planning.used_fallback,
        )

    duration_ms = int((time.perf_counter() - started) * 1000)

    if strict and not report.is_valid:
        from app.errors import InvalidEditError

        raise InvalidEditError(
            f"The edit left {report.count} constraint violation(s): {report.summary()}"
        )

    logger.info(
        "Edit revision %d: %d column(s) changed, %d recomputed, %d refused, %d ms",
        revision,
        len(changed),
        len(recomputed),
        len(planning.rejections),
        duration_ms,
    )

    return EditOutcome(
        frames=working,
        plan=edited_plan,
        planning=planning,
        report=report,
        pools=pools,
        seed=seed,
        revision=revision,
        changed=changed,
        recomputed=recomputed,
        rows_changed=rows_changed,
        rejections=planning.rejections,
        unexpressed=planning.edit.unexpressed,
        repair_passes=repair_passes,
        repair_actions=repair_actions,
        warnings=warnings,
        duration_ms=duration_ms,
    )
