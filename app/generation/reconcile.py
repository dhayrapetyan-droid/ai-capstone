"""Reconcile a generation plan against the schema. The schema always wins.

This is the load-bearing safety component of Phase 1. Gemini's plan is *data*,
not instructions: before a single row is generated, every claim it makes is
checked against the parsed schema, and anything that contradicts the schema is
overwritten. A plan can be creative about what a salary looks like; it cannot be
creative about whether ``email`` is nullable.

Repair is deterministic and local. A column Gemini got wrong is patched from the
heuristic planner rather than triggering a fresh round-trip — cheaper, faster,
and far more predictable than asking the model to try again.

Every change is recorded in a :class:`PlanCorrection` so the UI can show what was
adjusted and the tracer can record how much the model had to be corrected.
"""

from __future__ import annotations

import logging
from datetime import date

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.generation.heuristic import build_heuristic_plan, plan_column
from app.models.plan import (
    ColumnGenerationPlan,
    ColumnRelationRule,
    GenerationPlan,
    NumericDistribution,
    RelationRuleKind,
    SemanticType,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import BaseType, CheckKind, Column, SchemaModel, Table

logger = logging.getLogger(__name__)


class PlanCorrection(BaseModel):
    """One thing the plan claimed that the schema disagreed with."""

    table: str
    column: str | None = None
    field_name: str
    reason: str

    def __str__(self) -> str:
        target = f"{self.table}.{self.column}" if self.column else self.table
        return f"{target}.{self.field_name}: {self.reason}"


class ReconciledPlan(BaseModel):
    """A plan that is guaranteed consistent with its schema."""

    plan: GenerationPlan
    corrections: list[PlanCorrection] = Field(default_factory=list)

    @property
    def correction_count(self) -> int:
        return len(self.corrections)

    @property
    def was_corrected(self) -> bool:
        return bool(self.corrections)


class _Reconciler:
    def __init__(
        self,
        plan: GenerationPlan,
        schema: SchemaModel,
        *,
        base_rows: int,
        settings: Settings,
    ) -> None:
        self.plan = plan
        self.schema = schema
        self.base_rows = base_rows
        self.settings = settings
        self.corrections: list[PlanCorrection] = []
        # Used to patch anything the model got wrong or left out.
        self.fallback = build_heuristic_plan(schema, base_rows)

    def _note(self, table: str, field_name: str, reason: str, column: str | None = None) -> None:
        self.corrections.append(
            PlanCorrection(table=table, column=column, field_name=field_name, reason=reason)
        )

    # ------------------------------------------------------------- columns --

    def _fallback_column(self, table: Table, column: Column) -> ColumnGenerationPlan:
        fallback_table = self.fallback.table(table.name)
        existing = fallback_table.column(column.name) if fallback_table else None
        return existing or plan_column(column, table)

    def _reconcile_column(
        self, plan: ColumnGenerationPlan, column: Column, table: Table
    ) -> ColumnGenerationPlan:
        name = table.name

        # -- 1. Structural roles are not the model's to choose.
        #
        # Foreign keys are settled first: a column that is both a foreign key and
        # part of a composite primary key must draw its values from the parent,
        # not from a counter.
        if table.foreign_key_for(column.name):
            if plan.strategy is not Strategy.FOREIGN_KEY:
                self._note(
                    name,
                    "strategy",
                    "foreign key values must be sampled from the parent table",
                    column.name,
                )
                plan.strategy = Strategy.FOREIGN_KEY
                plan.semantic_type = SemanticType.FOREIGN_KEY
            if column.is_primary_key:
                plan.nullable_probability = 0.0

        elif column.is_primary_key:
            # Only integer and UUID keys have a canonical strategy. A textual key
            # keeps whatever the plan chose, since any generator will do as long
            # as the values are unique.
            expected: Strategy | None = None
            if column.type.base is BaseType.UUID:
                expected = Strategy.FAKER
            elif column.type.base.is_integer:
                expected = Strategy.SEQUENTIAL

            if expected is not None and plan.strategy is not expected:
                self._note(name, "strategy", f"primary key must use {expected.value}", column.name)
                plan.strategy = expected
                plan.semantic_type = (
                    SemanticType.UUID_VALUE
                    if column.type.base is BaseType.UUID
                    else SemanticType.PRIMARY_KEY
                )
            elif expected is None and plan.strategy is Strategy.SEQUENTIAL:
                # A counter would put integers into a text column.
                fallback = self._fallback_column(table, column)
                self._note(
                    name,
                    "strategy",
                    f"a counter cannot fill {column.type.render_pg()}; "
                    f"replaced with {fallback.strategy.value}",
                    column.name,
                )
                plan.strategy = fallback.strategy
                plan.semantic_type = fallback.semantic_type
                plan.pattern = fallback.pattern

            plan.unique = True
            plan.nullable_probability = 0.0

        # -- 2. Nullability follows the schema, never the plan.
        if not column.nullable and plan.nullable_probability > 0:
            self._note(
                name,
                "nullable_probability",
                f"column is NOT NULL, so {plan.nullable_probability} was reset to 0",
                column.name,
            )
            plan.nullable_probability = 0.0

        # -- 3. Uniqueness follows the schema.
        if (column.is_unique or column.is_primary_key) and not plan.unique:
            self._note(name, "unique", "schema declares this column UNIQUE", column.name)
            plan.unique = True

        # A unique column cannot also be mostly empty, or it will run out of values.
        if plan.unique and plan.nullable_probability > 0.2:
            self._note(
                name,
                "nullable_probability",
                "unique columns cannot be mostly null",
                column.name,
            )
            plan.nullable_probability = 0.0

        # -- 4. Enum domains are fixed by the schema.
        allowed = column.allowed_values
        if allowed:
            if plan.strategy is not Strategy.CATEGORICAL:
                self._note(
                    name, "strategy", "column has a fixed set of allowed values", column.name
                )
                plan.strategy = Strategy.CATEGORICAL
                plan.semantic_type = SemanticType.CATEGORICAL

            illegal = [v for v in plan.allowed_values if v not in allowed]
            if illegal or not plan.allowed_values:
                if illegal:
                    self._note(
                        name,
                        "allowed_values",
                        f"dropped values not permitted by the schema: {illegal}",
                        column.name,
                    )
                kept = [v for v in plan.allowed_values if v in allowed]
                plan.allowed_values = kept or list(allowed)

            # Weights must line up with values, or be absent.
            if plan.value_weights and len(plan.value_weights) != len(plan.allowed_values):
                self._note(
                    name,
                    "value_weights",
                    "weights did not match the number of allowed values",
                    column.name,
                )
                plan.value_weights = []
            if any(w < 0 for w in plan.value_weights):
                self._note(name, "value_weights", "negative weights are not valid", column.name)
                plan.value_weights = []
        elif plan.strategy is Strategy.CATEGORICAL and not plan.allowed_values:
            fallback = self._fallback_column(table, column)
            self._note(
                name,
                "strategy",
                "categorical strategy without any values; replaced from heuristics",
                column.name,
            )
            plan.strategy = fallback.strategy
            plan.semantic_type = fallback.semantic_type
            plan.numeric = fallback.numeric
            plan.date_min, plan.date_max = fallback.date_min, fallback.date_max
            plan.pattern = fallback.pattern

        # -- 5. Booleans.
        if column.type.base is BaseType.BOOLEAN and plan.strategy not in (
            Strategy.BOOLEAN,
            Strategy.CONSTANT,
        ):
            self._note(name, "strategy", "boolean column", column.name)
            plan.strategy = Strategy.BOOLEAN
            plan.semantic_type = SemanticType.BOOLEAN_FLAG

        # -- 6. Numeric bounds are intersected with the type and its CHECKs.
        if plan.strategy is Strategy.NUMERIC_DISTRIBUTION:
            plan.numeric = self._reconcile_numeric(
                plan.numeric, column, table, plan_column_name=column.name
            )

        # -- 7. Temporal bounds must be ordered and parseable.
        if plan.strategy is Strategy.DATE_RANGE:
            self._reconcile_dates(plan, column, table)

        # -- 8. Strategy must match the storage type at a basic level.
        self._reconcile_strategy_type_fit(plan, column, table)

        return plan

    def _reconcile_numeric(
        self,
        numeric: NumericDistribution | None,
        column: Column,
        table: Table,
        *,
        plan_column_name: str,
    ) -> NumericDistribution:
        """Clamp a numeric range to what the column can physically and legally hold."""
        fallback = self._fallback_column(table, column).numeric
        if numeric is None:
            self._note(
                table.name,
                "numeric",
                "numeric strategy without a distribution; filled from heuristics",
                plan_column_name,
            )
            return fallback or NumericDistribution()

        low = numeric.minimum
        high = numeric.maximum

        # CHECK constraints are hard limits.
        for check in column.checks:
            if check.kind in (CheckKind.RANGE, CheckKind.COMPARISON):
                if check.min_value is not None:
                    bound = float(check.min_value)
                    if low is None or low < bound:
                        self._note(
                            table.name,
                            "numeric.minimum",
                            f"raised to {bound} to satisfy a CHECK constraint",
                            plan_column_name,
                        )
                        low = bound
                if check.max_value is not None:
                    bound = float(check.max_value)
                    if high is None or high > bound:
                        self._note(
                            table.name,
                            "numeric.maximum",
                            f"lowered to {bound} to satisfy a CHECK constraint",
                            plan_column_name,
                        )
                        high = bound

        # The physical type is the outer limit.
        bounds = column.type.value_bounds()
        if bounds is not None:
            type_low, type_high = float(bounds[0]), float(bounds[1])
            if low is None or low < type_low:
                low = type_low if low is not None else type_low
            if high is None or high > type_high:
                if high is not None:
                    self._note(
                        table.name,
                        "numeric.maximum",
                        f"lowered to {type_high}, the limit of "
                        f"{column.type.render_pg()}",
                        plan_column_name,
                    )
                high = type_high

        if low is not None and high is not None and low > high:
            self._note(
                table.name, "numeric", "minimum exceeded maximum; bounds swapped", plan_column_name
            )
            low, high = high, low

        decimals = numeric.decimals
        expected_decimals = (
            0 if column.type.base.is_integer else (column.type.scale if column.type.scale else 2)
        )
        if decimals is None or decimals != expected_decimals:
            decimals = expected_decimals

        return NumericDistribution(
            kind=numeric.kind,
            minimum=low,
            maximum=high,
            mean=numeric.mean,
            stddev=numeric.stddev,
            decimals=decimals,
            outlier_fraction=numeric.outlier_fraction,
        )

    def _reconcile_dates(
        self, plan: ColumnGenerationPlan, column: Column, table: Table
    ) -> None:
        if not plan.date_min or not plan.date_max:
            fallback = self._fallback_column(table, column)
            plan.date_min = plan.date_min or fallback.date_min
            plan.date_max = plan.date_max or fallback.date_max
            self._note(
                table.name, "date_range", "missing bound filled from heuristics", column.name
            )
            return

        low = date.fromisoformat(plan.date_min)
        high = date.fromisoformat(plan.date_max)
        if low > high:
            self._note(table.name, "date_range", "bounds were reversed", column.name)
            plan.date_min, plan.date_max = plan.date_max, plan.date_min

    def _reconcile_strategy_type_fit(
        self, plan: ColumnGenerationPlan, column: Column, table: Table
    ) -> None:
        """Catch strategies that cannot possibly produce a valid value."""
        base = column.type.base
        incompatible = (
            (plan.strategy is Strategy.DATE_RANGE and not base.is_temporal)
            or (plan.strategy is Strategy.NUMERIC_DISTRIBUTION and not base.is_numeric)
            or (plan.strategy is Strategy.BOOLEAN and base is not BaseType.BOOLEAN)
        )
        if not incompatible:
            return

        fallback = self._fallback_column(table, column)
        self._note(
            table.name,
            "strategy",
            f"{plan.strategy.value} cannot produce {column.type.render_pg()}; "
            f"replaced with {fallback.strategy.value}",
            column.name,
        )
        plan.strategy = fallback.strategy
        plan.semantic_type = fallback.semantic_type
        plan.numeric = fallback.numeric
        plan.date_min, plan.date_max = fallback.date_min, fallback.date_max
        plan.pattern = fallback.pattern

    # -------------------------------------------------------------- tables --

    def _reconcile_table(
        self, table: Table, table_plan: TableGenerationPlan | None
    ) -> TableGenerationPlan:
        fallback = self.fallback.table(table.name)
        assert fallback is not None  # the heuristic covers every table by construction

        if table_plan is None:
            self._note(table.name, "table", "missing from the plan; built from heuristics")
            return fallback

        # Every column must be planned, exactly once, in schema order.
        reconciled_columns: list[ColumnGenerationPlan] = []
        seen: set[str] = set()
        for column in table.columns:
            column_plan = table_plan.column(column.name)
            if column_plan is None:
                self._note(
                    table.name,
                    "column",
                    "missing from the plan; filled from heuristics",
                    column.name,
                )
                reconciled_columns.append(self._fallback_column(table, column))
                continue
            if column.name in seen:
                continue
            seen.add(column.name)
            column_plan.column = column.name  # canonicalise casing
            reconciled_columns.append(self._reconcile_column(column_plan, column, table))

        unknown = [c.column for c in table_plan.columns if table.column(c.column) is None]
        if unknown:
            self._note(
                table.name, "columns", f"dropped columns that are not in the schema: {unknown}"
            )

        table_plan.columns = reconciled_columns
        table_plan.table = table.name
        table_plan.row_count = self._reconcile_row_count(table, table_plan)
        table_plan.relation_rules = self._reconcile_relation_rules(table, table_plan, fallback)
        table_plan.aggregate_rules = [
            rule
            for rule in table_plan.aggregate_rules
            if self._aggregate_rule_is_valid(table, rule)
        ]
        table_plan.foreign_key_distributions = [
            distribution
            for distribution in table_plan.foreign_key_distributions
            if all(table.column(c) is not None for c in distribution.columns)
        ]
        return table_plan

    def _reconcile_row_count(self, table: Table, table_plan: TableGenerationPlan) -> int:
        count = table_plan.row_count
        low = self.settings.min_rows_per_table
        high = min(self.settings.max_rows_per_table, self.base_rows * 20)

        if count < low or count > high:
            clamped = max(low, min(count, high))
            self._note(
                table.name,
                "row_count",
                f"{count} clamped to {clamped} (allowed range {low}-{high})",
            )
            count = clamped
        return count

    def _reconcile_relation_rules(
        self,
        table: Table,
        table_plan: TableGenerationPlan,
        fallback: TableGenerationPlan,
    ) -> list[ColumnRelationRule]:
        """Drop rules naming unknown columns; keep heuristic rules the model missed."""
        kept: list[ColumnRelationRule] = []
        for rule in table_plan.relation_rules:
            missing = [c for c in rule.columns if table.column(c) is None]
            if missing:
                self._note(
                    table.name,
                    "relation_rules",
                    f"dropped a rule naming unknown column(s) {missing}",
                )
                continue
            if rule.condition_column and table.column(rule.condition_column) is None:
                self._note(
                    table.name,
                    "relation_rules",
                    f"dropped a rule with unknown condition column "
                    f"'{rule.condition_column}'",
                )
                continue
            kept.append(rule)

        # The heuristic's structural rules are cheap insurance; add any the model
        # did not already express over the same columns.
        covered = {(r.kind, tuple(sorted(r.columns))) for r in kept}
        for rule in fallback.relation_rules:
            if (rule.kind, tuple(sorted(rule.columns))) not in covered:
                kept.append(rule)

        return [r for r in kept if self._rule_is_satisfiable(table, table_plan, r)]

    def _rule_is_satisfiable(
        self, table: Table, table_plan: TableGenerationPlan, rule: ColumnRelationRule
    ) -> bool:
        """Drop rules that no amount of generation could satisfy.

        ``reviewer_id != employee_id`` is impossible if the shared parent has a
        single row: both foreign keys must point at it. Better to drop the rule
        during planning than to fail validation and then repair in circles.
        """
        if rule.kind is not RelationRuleKind.NOT_EQUAL or len(rule.columns) < 2:
            return True

        for column_name in rule.columns[:2]:
            foreign_key = table.foreign_key_for(column_name)
            if foreign_key is None:
                continue
            parent_plan = self.plan.table(foreign_key.ref_table)
            parent_rows = (
                parent_plan.row_count
                if parent_plan is not None
                else self.fallback.table(foreign_key.ref_table).row_count
            )
            if parent_rows < 2:
                self._note(
                    table.name,
                    "relation_rules",
                    f"dropped '{' != '.join(rule.columns[:2])}': "
                    f"'{foreign_key.ref_table}' has only {parent_rows} row(s), so both "
                    f"keys must point at the same row",
                )
                return False

        return True

    def _aggregate_rule_is_valid(self, table: Table, rule) -> bool:  # noqa: ANN001
        if table.column(rule.target_column) is None:
            self._note(
                table.name,
                "aggregate_rules",
                f"dropped a rule targeting unknown column '{rule.target_column}'",
            )
            return False
        child = self.schema.table(rule.child_table)
        if child is None or child.column(rule.child_value_column) is None:
            self._note(
                table.name,
                "aggregate_rules",
                f"dropped a rule referencing unknown child "
                f"{rule.child_table}.{rule.child_value_column}",
            )
            return False
        if child.column(rule.child_foreign_key_column) is None:
            self._note(
                table.name,
                "aggregate_rules",
                f"dropped a rule with unknown foreign key "
                f"{rule.child_table}.{rule.child_foreign_key_column}",
            )
            return False
        return True

    # --------------------------------------------------------- cross-table --

    def _enforce_unique_foreign_key_capacity(self, plan: GenerationPlan) -> None:
        """A one-to-one child cannot have more rows than its parent.

        If ``subscriptions.account_id`` is UNIQUE and there are 50 accounts, then
        at most 50 subscriptions can exist. Without this the generator would be
        asked to draw more distinct parent keys than exist.
        """
        counts = {t.table: t.row_count for t in plan.tables}
        for table in self.schema.tables:
            table_plan = plan.table(table.name)
            if table_plan is None:
                continue
            for foreign_key in table.foreign_keys:
                unique = all(
                    (column := table.column(name)) is not None
                    and (column.is_unique or column.is_primary_key)
                    for name in foreign_key.columns
                )
                if not unique:
                    continue
                parent_rows = counts.get(foreign_key.ref_table)
                if parent_rows is None or table_plan.row_count <= parent_rows:
                    continue
                self._note(
                    table.name,
                    "row_count",
                    f"reduced from {table_plan.row_count} to {parent_rows}: "
                    f"unique foreign key to '{foreign_key.ref_table}' allows no more",
                )
                table_plan.row_count = parent_rows
                counts[table.name] = parent_rows

    # ------------------------------------------------------------------ run --

    def run(self) -> ReconciledPlan:
        tables = [
            self._reconcile_table(table, self.plan.table(table.name))
            for table in self.schema.tables
        ]

        unknown = [t.table for t in self.plan.tables if self.schema.table(t.table) is None]
        if unknown:
            self._note("<plan>", "tables", f"dropped tables not in the schema: {unknown}")

        reconciled = GenerationPlan(
            dataset_description=self.plan.dataset_description
            or f"Synthetic dataset for a {len(self.schema.tables)}-table schema.",
            domain=self.plan.domain or "generic",
            global_notes=self.plan.global_notes,
            tables=tables,
        )
        self._enforce_unique_foreign_key_capacity(reconciled)

        return ReconciledPlan(plan=reconciled, corrections=self.corrections)


def reconcile_plan(
    plan: GenerationPlan,
    schema: SchemaModel,
    *,
    base_rows: int = 1000,
    settings: Settings | None = None,
) -> ReconciledPlan:
    """Make a generation plan consistent with its schema.

    The returned plan is guaranteed to cover every table and column exactly once,
    in schema order, with no claim that contradicts the schema.
    """
    result = _Reconciler(
        plan.model_copy(deep=True),
        schema,
        base_rows=base_rows,
        settings=settings or get_settings(),
    ).run()

    if result.corrections:
        logger.info(
            "Reconciled generation plan with %d correction(s)", len(result.corrections)
        )
    return result
