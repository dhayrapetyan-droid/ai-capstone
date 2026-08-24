"""Row-level consistency rules, derived columns, and parent rollups.

Three jobs, all applied after a table's columns have been filled independently:

* **Relation rules** make a row internally coherent — an end date after its start
  date, an available count no greater than the total, a reviewer who is not the
  person under review.
* **Derived columns** compute a value from other columns, optionally reaching
  into a parent table through a foreign key (``quantity * menu.price``).
* **Aggregate rules** run last, once every table exists, so a parent can
  summarise its children (an order's total is the sum of its line items).

Expressions are **interpreted, never executed**. ``compute_expression`` parses
the text into a Python AST and walks a strict whitelist of node types; anything
outside simple arithmetic over column references is rejected. There is no
``eval`` and no ``exec`` anywhere in this module, which is what lets us accept an
expression that a language model wrote.
"""

from __future__ import annotations

import ast
import datetime as dt
import logging
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from app.models.plan import AggregateKind, AggregateRule, ColumnRelationRule, RelationRuleKind
from app.models.schema import BaseType, SchemaModel, Table

logger = logging.getLogger(__name__)

#: The only AST nodes an expression may contain. Everything else — calls,
#: subscripts, comparisons, comprehensions, lambdas — is rejected.
_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.USub,
    ast.UAdd,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Name,
    ast.Attribute,
    ast.Constant,
    ast.Load,
)


class UnsafeExpressionError(ValueError):
    """The expression used a construct outside the permitted arithmetic subset."""


@dataclass(slots=True)
class ExpressionContext:
    """Everything needed to resolve names inside an expression."""

    frame: pd.DataFrame
    table: Table
    schema: SchemaModel
    #: Already-generated frames, keyed by table name, for foreign-key lookups.
    frames: dict[str, pd.DataFrame]


def _validate_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise UnsafeExpressionError(
                f"'{type(node).__name__}' is not allowed in a generation expression"
            )
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise UnsafeExpressionError("only numeric literals are allowed")


def expression_references(expression: str) -> tuple[set[str], set[tuple[str, str]]]:
    """What an expression reads: ``(local columns, (parent_table, parent_column))``.

    Exists for the editor, which has to decide whether a derived column needs
    recomputing after some other column changed. It answers that by parsing,
    never by matching substrings: ``price`` appears inside ``unit_price``, and a
    substring check would recompute columns that read neither.

    Parsing and validation are the same ones :func:`compute_expression` uses, so
    an expression this function skips is exactly an expression that would have
    been skipped at generation time. Names are lowercased to match the rest of
    the codebase's case-insensitive identifier handling.
    """
    if not expression:
        return set(), set()
    try:
        tree = ast.parse(expression, mode="eval")
        _validate_ast(tree)
    except (SyntaxError, UnsafeExpressionError):
        return set(), set()

    local: set[str] = set()
    parents: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                parents.add((node.value.id.lower(), node.attr.lower()))
        elif isinstance(node, ast.Name):
            local.add(node.id.lower())

    # `menu` in `menu.price` parses as a Name inside the Attribute, so drop any
    # local name that is really the table half of a parent reference.
    local -= {table for table, _ in parents}
    return local, parents


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _resolve_parent_column(context: ExpressionContext, table_name: str, column: str) -> pd.Series:
    """Follow a foreign key into a parent table and pull one of its columns back.

    ``menu.price`` on ``order_items`` means: for each row, find the menu row this
    row points at, and take its price.
    """
    parent_name = table_name.lower()
    foreign_key = next(
        (fk for fk in context.table.foreign_keys if fk.ref_table == parent_name), None
    )
    if foreign_key is None:
        raise UnsafeExpressionError(
            f"'{context.table.name}' has no foreign key to '{parent_name}'"
        )

    parent_frame = context.frames.get(parent_name)
    if parent_frame is None:
        raise UnsafeExpressionError(f"table '{parent_name}' has not been generated yet")
    if column not in parent_frame.columns:
        raise UnsafeExpressionError(f"'{parent_name}' has no column '{column}'")

    local_column = foreign_key.columns[0]
    parent_key = foreign_key.ref_columns[0]
    if local_column not in context.frame.columns:
        raise UnsafeExpressionError(f"'{context.table.name}' has no column '{local_column}'")

    lookup = pd.Series(
        parent_frame[column].to_numpy(), index=parent_frame[parent_key].to_numpy()
    )
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    return context.frame[local_column].map(lookup)


def _evaluate(node: ast.AST, context: ExpressionContext) -> pd.Series | float:
    match node:
        case ast.Expression():
            return _evaluate(node.body, context)

        case ast.Constant():
            return float(node.value)

        case ast.Name():
            if node.id not in context.frame.columns:
                raise UnsafeExpressionError(f"unknown column '{node.id}'")
            return _numeric(context.frame[node.id])

        case ast.Attribute():
            if not isinstance(node.value, ast.Name):
                raise UnsafeExpressionError("only 'table.column' references are supported")
            return _numeric(_resolve_parent_column(context, node.value.id, node.attr))

        case ast.UnaryOp():
            operand = _evaluate(node.operand, context)
            return -operand if isinstance(node.op, ast.USub) else operand

        case ast.BinOp():
            left = _evaluate(node.left, context)
            right = _evaluate(node.right, context)
            match node.op:
                case ast.Add():
                    return left + right
                case ast.Sub():
                    return left - right
                case ast.Mult():
                    return left * right
                case ast.Div():
                    # Division by zero yields NaN, which the caller fills.
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return left / right
                case _:
                    raise UnsafeExpressionError("unsupported arithmetic operator")

        case _:
            raise UnsafeExpressionError(f"unsupported expression node {type(node).__name__}")


def compute_expression(expression: str, context: ExpressionContext) -> pd.Series:
    """Evaluate a restricted arithmetic expression over the current table.

    Supports column names, ``parent_table.column`` foreign-key lookups, numeric
    literals, and ``+ - * /``. Anything else raises ``UnsafeExpressionError``.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"could not parse expression: {expression!r}") from exc

    _validate_ast(tree)
    result = _evaluate(tree, context)

    if not isinstance(result, pd.Series):
        return pd.Series([result] * len(context.frame), index=context.frame.index)
    return result


# --------------------------------------------------------------------------- #
# Relation rules
# --------------------------------------------------------------------------- #


def _is_temporal(frame: pd.DataFrame, column: str) -> bool:
    non_null = frame[column].dropna()
    if non_null.empty:
        return False
    return isinstance(non_null.iloc[0], dt.date | dt.datetime | pd.Timestamp)


def _apply_order(frame: pd.DataFrame, rule: ColumnRelationRule, rng) -> None:  # noqa: ANN001
    """Ensure ``columns[1]`` never precedes ``columns[0]``."""
    earlier, later = rule.columns[0], rule.columns[1]
    if earlier not in frame.columns or later not in frame.columns:
        return

    both_present = frame[earlier].notna() & frame[later].notna()
    if not both_present.any():
        return

    if _is_temporal(frame, earlier):
        earlier_values = pd.to_datetime(frame.loc[both_present, earlier])
        later_values = pd.to_datetime(frame.loc[both_present, later])
        broken = later_values < earlier_values
        if not broken.any():
            return
        # Push the later date past the earlier one rather than swapping, which
        # would move a start date into the future.
        offsets = pd.to_timedelta(rng.integers(1, 400, size=int(broken.sum())), unit="D")
        repaired = earlier_values[broken] + offsets
        is_date = isinstance(frame[later].dropna().iloc[0], dt.date) and not isinstance(
            frame[later].dropna().iloc[0], dt.datetime
        )
        values = repaired.dt.date if is_date else repaired.dt.to_pydatetime()
        frame.loc[both_present & broken.reindex(frame.index, fill_value=False), later] = list(
            values
        )
        return

    earlier_numeric = _numeric(frame.loc[both_present, earlier])
    later_numeric = _numeric(frame.loc[both_present, later])
    broken = later_numeric < earlier_numeric
    if broken.any():
        index = broken[broken].index
        frame.loc[index, later] = frame.loc[index, earlier]


def _apply_less_or_equal(frame: pd.DataFrame, rule: ColumnRelationRule) -> None:
    """Ensure ``columns[0] <= columns[1]``."""
    smaller, larger = rule.columns[0], rule.columns[1]
    if smaller not in frame.columns or larger not in frame.columns:
        return

    both_present = frame[smaller].notna() & frame[larger].notna()
    if not both_present.any():
        return

    smaller_values = _numeric(frame.loc[both_present, smaller])
    larger_values = _numeric(frame.loc[both_present, larger])
    broken = smaller_values > larger_values
    if not broken.any():
        return

    index = broken[broken].index
    is_integer = frame[smaller].dropna().map(lambda v: isinstance(v, int | np.integer)).all()
    replacement = larger_values[broken]
    frame.loc[index, smaller] = (
        [int(v) for v in replacement] if is_integer else list(replacement)
    )


def _apply_not_equal(frame: pd.DataFrame, rule: ColumnRelationRule, rng) -> None:  # noqa: ANN001
    """Ensure two columns of the same row hold different values.

    Used where two foreign keys point at the same parent — nobody reviews
    themselves. Offending rows are pointed at a different, existing parent value
    so referential integrity is preserved.
    """
    first, second = rule.columns[0], rule.columns[1]
    if first not in frame.columns or second not in frame.columns:
        return

    clash = (frame[first] == frame[second]) & frame[first].notna() & frame[second].notna()
    if not clash.any():
        return

    candidates = frame[second].dropna().unique()
    if len(candidates) < 2:
        return

    index = frame.index[clash]
    picks = rng.integers(0, len(candidates), size=len(index))
    replacements = [candidates[p] for p in picks]

    # A random pick can land on the same value again; nudge those to a neighbour.
    for position, (row, value) in enumerate(zip(index, replacements, strict=True)):
        if value == frame.at[row, first]:
            replacements[position] = candidates[(picks[position] + 1) % len(candidates)]

    frame.loc[index, second] = replacements


def _apply_conditional_null(frame: pd.DataFrame, rule: ColumnRelationRule) -> None:
    """Blank a column except on rows whose condition column matches.

    This is what makes ``return_date`` present only for returned loans, rather
    than filled uniformly at random.
    """
    target = rule.columns[0]
    condition = rule.condition_column
    if target not in frame.columns or not condition or condition not in frame.columns:
        return
    if not rule.condition_values:
        return

    keep = frame[condition].isin(rule.condition_values)
    frame.loc[~keep, target] = None


def apply_relation_rules(
    frame: pd.DataFrame,
    rules: list[ColumnRelationRule],
    *,
    table: Table,
    schema: SchemaModel,
    frames: dict[str, pd.DataFrame],
    rng: np.random.Generator,
) -> list[str]:
    """Apply every rule in order. Returns human-readable notes about failures."""
    problems: list[str] = []

    for rule in rules:
        try:
            match rule.kind:
                case RelationRuleKind.ORDER if len(rule.columns) >= 2:
                    _apply_order(frame, rule, rng)
                case RelationRuleKind.LESS_OR_EQUAL if len(rule.columns) >= 2:
                    _apply_less_or_equal(frame, rule)
                case RelationRuleKind.NOT_EQUAL if len(rule.columns) >= 2:
                    _apply_not_equal(frame, rule, rng)
                case RelationRuleKind.CONDITIONAL_NULL:
                    _apply_conditional_null(frame, rule)
                case RelationRuleKind.DERIVED if rule.expression:
                    _apply_derived(frame, rule, table=table, schema=schema, frames=frames)
                case _:
                    continue
        except UnsafeExpressionError as exc:
            problems.append(f"{table.name}: skipped a rule — {exc}")
            logger.warning("Skipped relation rule on %s: %s", table.name, exc)

    return problems


def _apply_derived(
    frame: pd.DataFrame,
    rule: ColumnRelationRule,
    *,
    table: Table,
    schema: SchemaModel,
    frames: dict[str, pd.DataFrame],
) -> None:
    target = rule.columns[0]
    column = table.column(target)
    if column is None or target not in frame.columns:
        return

    context = ExpressionContext(frame=frame, table=table, schema=schema, frames=frames)
    values = compute_expression(rule.expression or "", context)
    frame[target] = pd.Series(
        _cast_to_column(values, column), index=frame.index, dtype=object
    )


def _cast_to_column(values: pd.Series, column) -> list:  # noqa: ANN001
    """Coerce a computed numeric series into the column's storage type."""
    filled = values.replace([np.inf, -np.inf], np.nan).fillna(0)

    bounds = column.type.value_bounds()
    if bounds is not None:
        filled = filled.clip(float(bounds[0]), float(bounds[1]))

    if column.type.base.is_integer:
        return [int(round(float(v))) for v in filled]
    if column.type.base is BaseType.NUMERIC:
        decimals = column.type.scale if column.type.scale is not None else 2
        exponent = Decimal(1).scaleb(-decimals)
        return [Decimal(float(v)).quantize(exponent) for v in filled]
    return [float(v) for v in filled]


# --------------------------------------------------------------------------- #
# Aggregate rollups
# --------------------------------------------------------------------------- #


_AGGREGATIONS = {
    AggregateKind.SUM: "sum",
    AggregateKind.COUNT: "count",
    AggregateKind.AVG: "mean",
    AggregateKind.MIN: "min",
    AggregateKind.MAX: "max",
}


def apply_aggregate_rule(
    parent_frame: pd.DataFrame,
    rule: AggregateRule,
    *,
    parent_table: Table,
    child_frame: pd.DataFrame,
    parent_key: str,
) -> None:
    """Fill a parent column from its children.

    Runs after every table exists, because a parent's rollup depends on rows that
    do not yet exist while the parent is being generated — the reverse of
    foreign-key insertion order.
    """
    column = parent_table.column(rule.target_column)
    if column is None or rule.target_column not in parent_frame.columns:
        return
    if rule.child_foreign_key_column not in child_frame.columns:
        return
    if rule.child_value_column not in child_frame.columns:
        return

    values = child_frame[rule.child_value_column]
    if rule.aggregate is not AggregateKind.COUNT:
        values = _numeric(values)

    grouped = values.groupby(child_frame[rule.child_foreign_key_column]).agg(
        _AGGREGATIONS[rule.aggregate]
    )

    mapped = parent_frame[parent_key].map(grouped).fillna(rule.default_when_empty)
    parent_frame[rule.target_column] = pd.Series(
        _cast_to_column(mapped, column), index=parent_frame.index, dtype=object
    )
