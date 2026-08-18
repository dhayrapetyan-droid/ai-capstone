"""Deterministic repair of constraint violations.

When validation fails, the cheap and predictable fix is to correct the offending
*values* — not to ask a language model to regenerate the dataset. A dangling
foreign key becomes a valid one by resampling from the parent; a duplicate email
gets a suffix; a rating of 7 is clamped to 5.

Repair runs in bounded passes, re-validating after each, and stops as soon as the
dataset is clean. Anything still broken after the final pass is a real failure
and is reported to the user rather than papered over — the database would reject
it at load time anyway.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from app.generation.engine import set_column
from app.generation.rules import apply_relation_rules
from app.generation.validator import (
    ValidationReport,
    Violation,
    ViolationKind,
    validate_dataset,
)
from app.models.plan import GenerationPlan
from app.models.schema import BaseType, CheckKind, Column, SchemaModel, Table

logger = logging.getLogger(__name__)

MAX_REPAIR_PASSES = 3


@dataclass(slots=True)
class RepairResult:
    """What repair managed to do."""

    frames: dict[str, pd.DataFrame]
    report: ValidationReport
    passes: int = 0
    #: Human-readable description of each fix applied.
    actions: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.report.is_valid


def _fallback_value(column: Column, rng: np.random.Generator) -> Any:
    """A safe, schema-legal value for a column that must not be NULL."""
    if column.allowed_values:
        return column.allowed_values[int(rng.integers(0, len(column.allowed_values)))]

    base = column.type.base
    if base.is_integer:
        return int(rng.integers(1, 1000))
    if base is BaseType.NUMERIC:
        decimals = column.type.scale if column.type.scale is not None else 2
        bounds = column.type.value_bounds()
        value = Decimal(str(round(float(rng.uniform(1, 100)), decimals)))
        if bounds is not None:
            value = min(max(value, bounds[0]), bounds[1])
        return value
    if base in (BaseType.REAL, BaseType.DOUBLE):
        return float(rng.uniform(1, 100))
    if base is BaseType.BOOLEAN:
        return bool(rng.integers(0, 2))
    if base is BaseType.DATE:
        return dt.date(2020, 1, 1) + dt.timedelta(days=int(rng.integers(0, 1800)))
    if base in (BaseType.TIMESTAMP, BaseType.TIMESTAMPTZ):
        return dt.datetime(2020, 1, 1) + dt.timedelta(minutes=int(rng.integers(0, 2_600_000)))
    if base is BaseType.TIME:
        return dt.time(int(rng.integers(0, 24)), int(rng.integers(0, 60)))
    if base is BaseType.UUID:
        import uuid

        return str(uuid.UUID(int=int(rng.integers(0, 2**63)), version=4))

    limit = column.type.max_text_length() or 16
    return f"value-{int(rng.integers(0, 10**6))}"[:limit]


def _repair_not_null(
    frame: pd.DataFrame, table: Table, violation: Violation, rng: np.random.Generator
) -> str | None:
    column = table.column(violation.column or "")
    if column is None or column.name not in frame.columns:
        return None

    missing = frame[column.name].isna()
    if not missing.any():
        return None

    # Prefer a value already present in the column: it is guaranteed legal and
    # keeps the column's distribution intact.
    existing = frame.loc[~missing, column.name].dropna()
    values = frame[column.name].tolist()

    for position in np.flatnonzero(missing.to_numpy()):
        if len(existing) > 0:
            values[position] = existing.iloc[int(rng.integers(0, len(existing)))]
        else:
            values[position] = _fallback_value(column, rng)

    set_column(frame, column.name, values)
    return f"{table.name}.{column.name}: filled {int(missing.sum())} NULL value(s)"


def _repair_dangling_foreign_key(
    frame: pd.DataFrame,
    table: Table,
    violation: Violation,
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> str | None:
    column_name = violation.column
    if not column_name or column_name not in frame.columns:
        return None

    foreign_key = table.foreign_key_for(column_name)
    if foreign_key is None:
        return None

    parent_frame = frames.get(foreign_key.ref_table)
    if parent_frame is None or parent_frame.empty:
        return None

    position = foreign_key.columns.index(column_name)
    referenced = foreign_key.ref_columns[position]
    if referenced not in parent_frame.columns:
        return None

    valid = parent_frame[referenced].dropna()
    if valid.empty:
        return None

    values = frame[column_name]
    dangling = values.notna() & ~values.isin(set(valid.tolist()))
    if not dangling.any():
        return None

    replacements = valid.iloc[rng.integers(0, len(valid), size=int(dangling.sum()))].tolist()
    updated = values.tolist()
    for position, index in enumerate(np.flatnonzero(dangling.to_numpy())):
        updated[index] = replacements[position]

    set_column(frame, column_name, updated)
    return (
        f"{table.name}.{column_name}: repointed {int(dangling.sum())} row(s) at "
        f"existing {foreign_key.ref_table} rows"
    )


def _repair_duplicates(
    frame: pd.DataFrame, table: Table, violation: Violation, rng: np.random.Generator
) -> str | None:
    """Give duplicate values a fresh, non-colliding replacement."""
    names = [n.strip() for n in (violation.column or "").split(",") if n.strip()]
    if not names:
        return None

    subset = [n for n in names if n in frame.columns]
    if not subset:
        return None

    duplicated = frame.duplicated(subset=subset)
    if not duplicated.any():
        return None

    # Change the last column of the group; it is least likely to be a key we
    # would break by editing.
    target_name = subset[-1]
    column = table.column(target_name)
    if column is None:
        return None

    values = frame[target_name].tolist()
    taken = set(frame[target_name].dropna().tolist())

    if column.type.base.is_integer:
        numeric = pd.to_numeric(frame[target_name], errors="coerce")
        candidate = int(numeric.max()) + 1 if numeric.notna().any() else 1
        for position in np.flatnonzero(duplicated.to_numpy()):
            while candidate in taken:
                candidate += 1
            values[position] = candidate
            taken.add(candidate)
            candidate += 1
    else:
        limit = column.type.max_text_length()
        for counter, position in enumerate(np.flatnonzero(duplicated.to_numpy())):
            base = "" if values[position] is None else str(values[position])
            suffix = counter
            candidate = f"{base}{suffix}"
            if limit and len(candidate) > limit:
                candidate = f"{base[: max(limit - len(str(suffix)), 0)]}{suffix}"
            while candidate in taken:
                suffix += 1
                candidate = f"{base}{suffix}"
                if limit and len(candidate) > limit:
                    candidate = f"{base[: max(limit - len(str(suffix)), 0)]}{suffix}"
            values[position] = candidate
            taken.add(candidate)

    set_column(frame, target_name, values)
    return f"{table.name}.{target_name}: made {int(duplicated.sum())} duplicate value(s) unique"


def _repair_allowed_values(
    frame: pd.DataFrame, table: Table, violation: Violation, rng: np.random.Generator
) -> str | None:
    column = table.column(violation.column or "")
    if column is None or not column.allowed_values or column.name not in frame.columns:
        return None

    values = frame[column.name]
    illegal = values.notna() & ~values.isin(column.allowed_values)
    if not illegal.any():
        return None

    picks = rng.integers(0, len(column.allowed_values), size=int(illegal.sum()))
    updated = values.tolist()
    for position, index in enumerate(np.flatnonzero(illegal.to_numpy())):
        updated[index] = column.allowed_values[picks[position]]

    set_column(frame, column.name, updated)
    return f"{table.name}.{column.name}: replaced {int(illegal.sum())} disallowed value(s)"


def _clamp_numeric(
    frame: pd.DataFrame, column: Column, low: float | None, high: float | None
) -> int:
    """Pull out-of-range numbers back inside their bounds. Returns rows changed."""
    numeric = pd.to_numeric(frame[column.name], errors="coerce")
    out_of_range = pd.Series(False, index=frame.index)
    if low is not None:
        out_of_range |= numeric.notna() & (numeric < low)
    if high is not None:
        out_of_range |= numeric.notna() & (numeric > high)
    if not out_of_range.any():
        return 0

    clamped = numeric.clip(lower=low, upper=high)
    values = frame[column.name].tolist()

    for index in np.flatnonzero(out_of_range.to_numpy()):
        value = clamped.iloc[index]
        if column.type.base.is_integer:
            values[index] = int(round(float(value)))
        elif column.type.base is BaseType.NUMERIC:
            decimals = column.type.scale if column.type.scale is not None else 2
            values[index] = Decimal(str(round(float(value), decimals)))
        else:
            values[index] = float(value)

    set_column(frame, column.name, values)
    return int(out_of_range.sum())


def _repair_numeric_range(
    frame: pd.DataFrame, table: Table, violation: Violation
) -> str | None:
    column = table.column(violation.column or "")
    if column is None or column.name not in frame.columns:
        return None
    bounds = column.type.value_bounds()
    if bounds is None:
        return None

    changed = _clamp_numeric(frame, column, float(bounds[0]), float(bounds[1]))
    if not changed:
        return None
    return f"{table.name}.{column.name}: clamped {changed} value(s) into the column's range"


def _repair_check(frame: pd.DataFrame, table: Table, violation: Violation) -> str | None:
    """Clamp values back inside a CHECK range, or replace an illegal member."""
    column = table.column(violation.column or "")
    if column is None or column.name not in frame.columns:
        return None

    for check in column.checks:
        if check.kind in (CheckKind.RANGE, CheckKind.COMPARISON):
            low = float(check.min_value) if check.min_value is not None else None
            high = float(check.max_value) if check.max_value is not None else None
            changed = _clamp_numeric(frame, column, low, high)
            if changed:
                return (
                    f"{table.name}.{column.name}: clamped {changed} value(s) to satisfy "
                    f"CHECK ({check.raw_sql})"
                )
        elif check.kind is CheckKind.IN_LIST and check.values:
            values = frame[column.name]
            illegal = values.notna() & ~values.isin(check.values)
            if illegal.any():
                updated = values.tolist()
                for index in np.flatnonzero(illegal.to_numpy()):
                    updated[index] = check.values[0]
                set_column(frame, column.name, updated)
                return (
                    f"{table.name}.{column.name}: replaced {int(illegal.sum())} value(s) "
                    f"outside the CHECK list"
                )
    return None


def _repair_text_length(frame: pd.DataFrame, table: Table, violation: Violation) -> str | None:
    column = table.column(violation.column or "")
    if column is None or column.name not in frame.columns:
        return None
    limit = column.type.max_text_length()
    if not limit:
        return None

    values = frame[column.name]
    too_long = values.map(lambda v: isinstance(v, str) and len(v) > limit)
    if not too_long.any():
        return None

    updated = [v[:limit] if isinstance(v, str) and len(v) > limit else v for v in values]
    set_column(frame, column.name, updated)
    return f"{table.name}.{column.name}: truncated {int(too_long.sum())} over-long value(s)"


def _repair_relation_rules(
    frame: pd.DataFrame,
    table: Table,
    schema: SchemaModel,
    frames: dict[str, pd.DataFrame],
    plan: GenerationPlan,
    rng: np.random.Generator,
) -> str | None:
    """Re-apply the table's row-level rules; they are idempotent by design."""
    table_plan = plan.table(table.name)
    if table_plan is None or not table_plan.relation_rules:
        return None

    apply_relation_rules(
        frame,
        table_plan.relation_rules,
        table=table,
        schema=schema,
        frames=frames,
        rng=rng,
    )
    return f"{table.name}: re-applied row-level consistency rules"


def _repair_violation(
    violation: Violation,
    *,
    frames: dict[str, pd.DataFrame],
    schema: SchemaModel,
    plan: GenerationPlan,
    rng: np.random.Generator,
) -> str | None:
    table = schema.table(violation.table)
    frame = frames.get(violation.table)
    if table is None or frame is None:
        return None

    match violation.kind:
        case ViolationKind.NOT_NULL:
            return _repair_not_null(frame, table, violation, rng)
        case ViolationKind.FOREIGN_KEY_DANGLING:
            return _repair_dangling_foreign_key(frame, table, violation, frames, rng)
        case ViolationKind.PRIMARY_KEY_DUPLICATE | ViolationKind.UNIQUE_DUPLICATE:
            return _repair_duplicates(frame, table, violation, rng)
        case ViolationKind.NOT_IN_ALLOWED_VALUES:
            return _repair_allowed_values(frame, table, violation, rng)
        case ViolationKind.NUMERIC_OUT_OF_RANGE:
            return _repair_numeric_range(frame, table, violation)
        case ViolationKind.CHECK_FAILED:
            return _repair_check(frame, table, violation)
        case ViolationKind.TEXT_TOO_LONG:
            return _repair_text_length(frame, table, violation)
        case ViolationKind.RELATION_RULE:
            return _repair_relation_rules(frame, table, schema, frames, plan, rng)
        case _:
            # ROW_COUNT, MISSING_TABLE and MISSING_COLUMN are structural: they
            # mean generation itself failed, and no value-level fix applies.
            return None


def repair_dataset(
    frames: dict[str, pd.DataFrame],
    schema: SchemaModel,
    plan: GenerationPlan,
    *,
    report: ValidationReport | None = None,
    seed: int = 42,
    max_passes: int = MAX_REPAIR_PASSES,
) -> RepairResult:
    """Fix what can be fixed deterministically, re-validating between passes.

    Foreign keys are repaired before uniqueness, and uniqueness before
    value-level fixes, because repointing a foreign key can itself create a
    duplicate in a junction table.
    """
    rng = np.random.default_rng(seed)
    current = report or validate_dataset(frames, schema, plan=plan)
    actions: list[str] = []
    passes = 0

    #: Lower sorts first. Structural fixes precede cosmetic ones.
    priority = {
        ViolationKind.FOREIGN_KEY_DANGLING: 0,
        ViolationKind.PRIMARY_KEY_DUPLICATE: 1,
        ViolationKind.UNIQUE_DUPLICATE: 2,
        ViolationKind.NOT_NULL: 3,
    }

    while not current.is_valid and passes < max_passes:
        passes += 1
        ordered = sorted(current.violations, key=lambda v: priority.get(v.kind, 9))

        repaired_any = False
        for violation in ordered:
            action = _repair_violation(
                violation, frames=frames, schema=schema, plan=plan, rng=rng
            )
            if action:
                actions.append(action)
                repaired_any = True

        if not repaired_any:
            # Nothing left that this module knows how to fix; another pass would
            # only repeat itself.
            break

        previous_count = current.count
        current = validate_dataset(frames, schema, plan=plan)

        if current.count >= previous_count:
            # The pass ran but fixed nothing, which means the remaining
            # violations are unsatisfiable rather than merely unrepaired —
            # a NOT_EQUAL rule against a single-row parent, say. Repeating the
            # same actions would only produce identical no-op passes.
            logger.info(
                "Repair pass %d made no progress (%d violation(s) remain); stopping.",
                passes,
                current.count,
            )
            break

    if actions:
        logger.info("Repaired dataset in %d pass(es): %d action(s)", passes, len(actions))

    return RepairResult(frames=frames, report=current, passes=passes, actions=actions)
