"""Independent verification that generated data satisfies the schema.

The generator is written to make violations impossible; this module assumes it
failed anyway. It re-derives every constraint from the *schema*, never from the
plan, so a bug in planning cannot hide a bug in generation.

Anything reported here is either repaired deterministically
(:mod:`app.generation.repair`) or raised to the user. Nothing is ignored — the
database would reject it at load time regardless, and a clear message now beats
an opaque constraint error later.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.models.plan import GenerationPlan, RelationRuleKind
from app.models.schema import BaseType, CheckKind, Column, SchemaModel, Table


class ViolationKind(StrEnum):
    NOT_NULL = "NOT_NULL"
    PRIMARY_KEY_DUPLICATE = "PRIMARY_KEY_DUPLICATE"
    UNIQUE_DUPLICATE = "UNIQUE_DUPLICATE"
    FOREIGN_KEY_DANGLING = "FOREIGN_KEY_DANGLING"
    CHECK_FAILED = "CHECK_FAILED"
    NOT_IN_ALLOWED_VALUES = "NOT_IN_ALLOWED_VALUES"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    TEXT_TOO_LONG = "TEXT_TOO_LONG"
    NUMERIC_OUT_OF_RANGE = "NUMERIC_OUT_OF_RANGE"
    ROW_COUNT = "ROW_COUNT"
    MISSING_TABLE = "MISSING_TABLE"
    MISSING_COLUMN = "MISSING_COLUMN"
    RELATION_RULE = "RELATION_RULE"


class Violation(BaseModel):
    """One constraint failure, with enough context to repair or explain it."""

    kind: ViolationKind
    table: str
    column: str | None = None
    message: str
    #: Number of offending rows.
    count: int = 0
    #: A few offending values, for the UI and for logs.
    samples: list[str] = Field(default_factory=list)
    #: Positional row indices, used by the repairer.
    row_indices: list[int] = Field(default_factory=list)

    def __str__(self) -> str:
        target = f"{self.table}.{self.column}" if self.column else self.table
        return f"[{self.kind.value}] {target}: {self.message}"


class ValidationReport(BaseModel):
    violations: list[Violation] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.violations

    @property
    def count(self) -> int:
        return len(self.violations)

    def by_kind(self, kind: ViolationKind) -> list[Violation]:
        return [v for v in self.violations if v.kind is kind]

    def for_table(self, table: str) -> list[Violation]:
        return [v for v in self.violations if v.table == table]

    def summary(self) -> str:
        if self.is_valid:
            return "All constraints satisfied."
        counts: dict[str, int] = {}
        for violation in self.violations:
            counts[violation.kind.value] = counts.get(violation.kind.value, 0) + 1
        return ", ".join(f"{kind}: {n}" for kind, n in sorted(counts.items()))


def _samples(series: pd.Series, limit: int = 3) -> list[str]:
    return [str(v) for v in series.head(limit).tolist()]


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


#: Python types acceptable for each normalised SQL base type.
_TYPE_EXPECTATIONS: dict[BaseType, tuple[type, ...]] = {
    BaseType.SMALLINT: (int, np.integer),
    BaseType.INTEGER: (int, np.integer),
    BaseType.BIGINT: (int, np.integer),
    BaseType.NUMERIC: (Decimal, int, float, np.integer, np.floating),
    BaseType.REAL: (float, int, np.floating, np.integer),
    BaseType.DOUBLE: (float, int, np.floating, np.integer),
    BaseType.VARCHAR: (str,),
    BaseType.CHAR: (str,),
    BaseType.TEXT: (str,),
    BaseType.UUID: (str,),
    BaseType.BOOLEAN: (bool, np.bool_),
    BaseType.DATE: (dt.date,),
    BaseType.TIMESTAMP: (dt.datetime, pd.Timestamp),
    BaseType.TIMESTAMPTZ: (dt.datetime, pd.Timestamp),
    BaseType.TIME: (dt.time,),
}


def _check_types(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []

    for column in table.columns:
        if column.name not in frame.columns:
            continue
        expected = _TYPE_EXPECTATIONS.get(column.type.base)
        if expected is None:
            continue

        values = frame[column.name].dropna()
        if values.empty:
            continue

        # bool is a subclass of int, so an integer column must reject True.
        if column.type.base.is_integer:
            bad = values.map(
                lambda v, types=expected: isinstance(v, bool) or not isinstance(v, types)
            )
        elif column.type.base is BaseType.DATE:
            # datetime is a subclass of date; a DATE column must hold plain dates.
            bad = values.map(
                lambda v: not isinstance(v, dt.date)
                or isinstance(v, dt.datetime | pd.Timestamp)
            )
        else:
            bad = values.map(lambda v, types=expected: not isinstance(v, types))

        if bad.any():
            offenders = values[bad]
            violations.append(
                Violation(
                    kind=ViolationKind.TYPE_MISMATCH,
                    table=table.name,
                    column=column.name,
                    message=(
                        f"{int(bad.sum())} value(s) are not compatible with "
                        f"{column.type.render_pg()}"
                    ),
                    count=int(bad.sum()),
                    samples=_samples(offenders),
                    row_indices=[frame.index.get_loc(i) for i in offenders.index[:200]],
                )
            )

    return violations


def _check_not_null(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []
    for column in table.columns:
        if column.nullable or column.name not in frame.columns:
            continue
        missing = frame[column.name].isna()
        if missing.any():
            violations.append(
                Violation(
                    kind=ViolationKind.NOT_NULL,
                    table=table.name,
                    column=column.name,
                    message=f"{int(missing.sum())} NULL value(s) in a NOT NULL column",
                    count=int(missing.sum()),
                    row_indices=[int(i) for i in np.flatnonzero(missing.to_numpy())[:500]],
                )
            )
    return violations


def _check_uniqueness(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []

    if table.primary_key and all(c in frame.columns for c in table.primary_key):
        duplicated = frame.duplicated(subset=table.primary_key)
        if duplicated.any():
            violations.append(
                Violation(
                    kind=ViolationKind.PRIMARY_KEY_DUPLICATE,
                    table=table.name,
                    column=", ".join(table.primary_key),
                    message=f"{int(duplicated.sum())} duplicate primary key value(s)",
                    count=int(duplicated.sum()),
                    samples=_samples(frame.loc[duplicated, table.primary_key[0]]),
                    row_indices=[int(i) for i in np.flatnonzero(duplicated.to_numpy())[:500]],
                )
            )

    for column in table.columns:
        if not column.is_unique or column.is_primary_key or column.name not in frame.columns:
            continue
        series = frame[column.name]
        duplicated = series.duplicated() & series.notna()
        if duplicated.any():
            violations.append(
                Violation(
                    kind=ViolationKind.UNIQUE_DUPLICATE,
                    table=table.name,
                    column=column.name,
                    message=f"{int(duplicated.sum())} duplicate value(s) in a UNIQUE column",
                    count=int(duplicated.sum()),
                    samples=_samples(series[duplicated]),
                    row_indices=[int(i) for i in np.flatnonzero(duplicated.to_numpy())[:500]],
                )
            )

    for group in table.unique_constraints:
        if not all(c in frame.columns for c in group):
            continue
        duplicated = frame.duplicated(subset=group) & frame[group].notna().all(axis=1)
        if duplicated.any():
            violations.append(
                Violation(
                    kind=ViolationKind.UNIQUE_DUPLICATE,
                    table=table.name,
                    column=", ".join(group),
                    message=f"{int(duplicated.sum())} duplicate value(s) for UNIQUE {tuple(group)}",
                    count=int(duplicated.sum()),
                    row_indices=[int(i) for i in np.flatnonzero(duplicated.to_numpy())[:500]],
                )
            )

    return violations


def _check_foreign_keys(
    frame: pd.DataFrame, table: Table, frames: dict[str, pd.DataFrame]
) -> list[Violation]:
    violations: list[Violation] = []

    for foreign_key in table.foreign_keys:
        parent_frame = frames.get(foreign_key.ref_table)
        if parent_frame is None:
            violations.append(
                Violation(
                    kind=ViolationKind.FOREIGN_KEY_DANGLING,
                    table=table.name,
                    column=", ".join(foreign_key.columns),
                    message=f"parent table '{foreign_key.ref_table}' was not generated",
                )
            )
            continue

        for local, referenced in zip(
            foreign_key.columns, foreign_key.ref_columns, strict=True
        ):
            if local not in frame.columns or referenced not in parent_frame.columns:
                continue

            values = frame[local]
            present = values.notna()
            if not present.any():
                continue

            valid = set(parent_frame[referenced].dropna().tolist())
            dangling = present & ~values.isin(valid)
            if dangling.any():
                violations.append(
                    Violation(
                        kind=ViolationKind.FOREIGN_KEY_DANGLING,
                        table=table.name,
                        column=local,
                        message=(
                            f"{int(dangling.sum())} value(s) do not exist in "
                            f"{foreign_key.ref_table}.{referenced}"
                        ),
                        count=int(dangling.sum()),
                        samples=_samples(values[dangling]),
                        row_indices=[int(i) for i in np.flatnonzero(dangling.to_numpy())[:500]],
                    )
                )

    return violations


def _check_allowed_values(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []
    for column in table.columns:
        allowed = column.allowed_values
        if not allowed or column.name not in frame.columns:
            continue
        values = frame[column.name]
        present = values.notna()
        illegal = present & ~values.isin(allowed)
        if illegal.any():
            violations.append(
                Violation(
                    kind=ViolationKind.NOT_IN_ALLOWED_VALUES,
                    table=table.name,
                    column=column.name,
                    message=(
                        f"{int(illegal.sum())} value(s) outside the permitted set "
                        f"{allowed}"
                    ),
                    count=int(illegal.sum()),
                    samples=_samples(values[illegal]),
                    row_indices=[int(i) for i in np.flatnonzero(illegal.to_numpy())[:500]],
                )
            )
    return violations


def _check_text_lengths(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []
    for column in table.columns:
        limit = column.type.max_text_length()
        if not limit or column.name not in frame.columns:
            continue
        values = frame[column.name].dropna()
        if values.empty:
            continue
        too_long = values.map(
            lambda v, width=limit: isinstance(v, str) and len(v) > width
        )
        if too_long.any():
            violations.append(
                Violation(
                    kind=ViolationKind.TEXT_TOO_LONG,
                    table=table.name,
                    column=column.name,
                    message=(
                        f"{int(too_long.sum())} value(s) exceed "
                        f"{column.type.render_pg()}"
                    ),
                    count=int(too_long.sum()),
                    samples=_samples(values[too_long]),
                    row_indices=[
                        frame.index.get_loc(i) for i in values[too_long].index[:500]
                    ],
                )
            )
    return violations


def _check_numeric_range(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []
    for column in table.columns:
        bounds = column.type.value_bounds()
        if bounds is None or column.name not in frame.columns:
            continue
        values = _numeric(frame[column.name]).dropna()
        if values.empty:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        out_of_range = (values < low) | (values > high)
        if out_of_range.any():
            violations.append(
                Violation(
                    kind=ViolationKind.NUMERIC_OUT_OF_RANGE,
                    table=table.name,
                    column=column.name,
                    message=(
                        f"{int(out_of_range.sum())} value(s) outside the range of "
                        f"{column.type.render_pg()}"
                    ),
                    count=int(out_of_range.sum()),
                    samples=_samples(values[out_of_range]),
                    row_indices=[
                        frame.index.get_loc(i) for i in values[out_of_range].index[:500]
                    ],
                )
            )
    return violations


def _check_predicate(
    frame: pd.DataFrame, table: Table, column: Column | None, check
) -> Violation | None:  # noqa: ANN001
    """Evaluate one CHECK predicate from the supported subset."""
    names = check.columns or ([column.name] if column else [])
    if not names or not all(n in frame.columns for n in names):
        return None

    match check.kind:
        case CheckKind.RANGE | CheckKind.COMPARISON:
            values = _numeric(frame[names[0]])
            present = values.notna()
            broken = pd.Series(False, index=frame.index)
            if check.min_value is not None:
                broken |= present & (values < float(check.min_value))
            if check.max_value is not None:
                broken |= present & (values > float(check.max_value))

        case CheckKind.IN_LIST:
            values = frame[names[0]]
            broken = values.notna() & ~values.isin(check.values or [])

        case CheckKind.COLUMN_ORDER if len(names) >= 2:
            left = _numeric(frame[names[0]])
            right = _numeric(frame[names[1]])
            if left.isna().all() or right.isna().all():
                # Not numeric — compare as dates instead.
                left = pd.to_datetime(frame[names[0]], errors="coerce")
                right = pd.to_datetime(frame[names[1]], errors="coerce")
            present = left.notna() & right.notna()
            operator = check.operator or "<="
            comparisons = {
                "<=": left > right,
                "<": left >= right,
                ">=": left < right,
                ">": left <= right,
                "=": left != right,
            }
            broken = present & comparisons.get(operator, pd.Series(False, index=frame.index))

        case _:
            return None

    if not broken.any():
        return None

    return Violation(
        kind=ViolationKind.CHECK_FAILED,
        table=table.name,
        column=names[0],
        message=f"{int(broken.sum())} row(s) violate CHECK ({check.raw_sql})",
        count=int(broken.sum()),
        samples=_samples(frame.loc[broken, names[0]]),
        row_indices=[int(i) for i in np.flatnonzero(broken.to_numpy())[:500]],
    )


def _check_constraints(frame: pd.DataFrame, table: Table) -> list[Violation]:
    violations: list[Violation] = []
    for column in table.columns:
        for check in column.checks:
            if not check.is_supported:
                continue
            violation = _check_predicate(frame, table, column, check)
            if violation is not None:
                violations.append(violation)
    for check in table.checks:
        if not check.is_supported:
            continue
        violation = _check_predicate(frame, table, None, check)
        if violation is not None:
            violations.append(violation)
    return violations


def _check_relation_rules(
    frame: pd.DataFrame, table: Table, plan: GenerationPlan
) -> list[Violation]:
    """Verify the plan's own row-level rules actually hold."""
    table_plan = plan.table(table.name)
    if table_plan is None:
        return []

    violations: list[Violation] = []
    for rule in table_plan.relation_rules:
        if len(rule.columns) < 2 or not all(c in frame.columns for c in rule.columns[:2]):
            continue
        first, second = rule.columns[0], rule.columns[1]

        match rule.kind:
            case RelationRuleKind.ORDER:
                left = pd.to_datetime(frame[first], errors="coerce")
                right = pd.to_datetime(frame[second], errors="coerce")
                if left.isna().all() or right.isna().all():
                    left, right = _numeric(frame[first]), _numeric(frame[second])
                broken = left.notna() & right.notna() & (right < left)
                message = f"{second} precedes {first}"

            case RelationRuleKind.LESS_OR_EQUAL:
                left, right = _numeric(frame[first]), _numeric(frame[second])
                broken = left.notna() & right.notna() & (left > right)
                message = f"{first} exceeds {second}"

            case RelationRuleKind.NOT_EQUAL:
                broken = (
                    frame[first].notna()
                    & frame[second].notna()
                    & (frame[first] == frame[second])
                )
                message = f"{first} equals {second}"

            case _:
                continue

        if broken.any():
            violations.append(
                Violation(
                    kind=ViolationKind.RELATION_RULE,
                    table=table.name,
                    column=f"{first}, {second}",
                    message=f"{int(broken.sum())} row(s) where {message}",
                    count=int(broken.sum()),
                    row_indices=[int(i) for i in np.flatnonzero(broken.to_numpy())[:500]],
                )
            )

    return violations


def validate_dataset(
    frames: dict[str, pd.DataFrame],
    schema: SchemaModel,
    *,
    plan: GenerationPlan | None = None,
    expected_row_counts: dict[str, int] | None = None,
) -> ValidationReport:
    """Check generated data against the schema. Returns every violation found."""
    violations: list[Violation] = []

    for table in schema.tables:
        frame = frames.get(table.name)
        if frame is None:
            violations.append(
                Violation(
                    kind=ViolationKind.MISSING_TABLE,
                    table=table.name,
                    message="table was not generated",
                )
            )
            continue

        missing_columns = [c.name for c in table.columns if c.name not in frame.columns]
        if missing_columns:
            violations.append(
                Violation(
                    kind=ViolationKind.MISSING_COLUMN,
                    table=table.name,
                    message=f"missing column(s): {', '.join(missing_columns)}",
                    count=len(missing_columns),
                )
            )

        if frame.empty:
            violations.append(
                Violation(
                    kind=ViolationKind.ROW_COUNT,
                    table=table.name,
                    message="table has no rows",
                )
            )
            continue

        expected = (expected_row_counts or {}).get(table.name)
        if expected is not None and len(frame) != expected:
            violations.append(
                Violation(
                    kind=ViolationKind.ROW_COUNT,
                    table=table.name,
                    message=f"expected {expected} rows, found {len(frame)}",
                    count=abs(len(frame) - expected),
                )
            )

        violations.extend(_check_types(frame, table))
        violations.extend(_check_not_null(frame, table))
        violations.extend(_check_uniqueness(frame, table))
        violations.extend(_check_foreign_keys(frame, table, frames))
        violations.extend(_check_allowed_values(frame, table))
        violations.extend(_check_text_lengths(frame, table))
        violations.extend(_check_numeric_range(frame, table))
        violations.extend(_check_constraints(frame, table))
        if plan is not None:
            violations.extend(_check_relation_rules(frame, table, plan))

    return ValidationReport(violations=violations)
