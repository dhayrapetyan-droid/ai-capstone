"""CHECK-constraint interpretation, restricted to a subset the generator can satisfy.

Anything outside the subset becomes ``CheckKind.UNSUPPORTED``. That is not a
failure: the raw SQL is still emitted into the generated PostgreSQL, so an
unsatisfied check surfaces as a loud constraint-creation error at load time
rather than as silently wrong data.

Supported shapes:

    col >= 1 AND col <= 5      -> RANGE
    col BETWEEN 1 AND 5        -> RANGE
    col > 0                    -> COMPARISON (one-sided)
    col IN ('a', 'b')          -> IN_LIST
    col_a <= col_b             -> COLUMN_ORDER (two columns of the same row)
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from sqlglot import exp

from app.models.schema import CheckKind, CheckPredicate

#: Comparison node -> (operator symbol, is_lower_bound).
_COMPARISONS: dict[type[exp.Expression], tuple[str, bool | None]] = {
    exp.GTE: (">=", True),
    exp.GT: (">", True),
    exp.LTE: ("<=", False),
    exp.LT: ("<", False),
    exp.EQ: ("=", None),
}


def _column_name(node: exp.Expression | None) -> str | None:
    if isinstance(node, exp.Column):
        return node.name.lower()
    if isinstance(node, exp.Identifier):
        return node.name.lower()
    return None


def _numeric_literal(node: exp.Expression | None) -> Decimal | None:
    if isinstance(node, exp.Neg):
        inner = _numeric_literal(node.this)
        return -inner if inner is not None else None
    if isinstance(node, exp.Literal) and not node.is_string:
        try:
            return Decimal(node.name)
        except (InvalidOperation, ValueError):
            return None
    return None


def _unsupported(expression: exp.Expression, columns: list[str] | None = None) -> CheckPredicate:
    return CheckPredicate(
        kind=CheckKind.UNSUPPORTED,
        raw_sql=expression.sql(dialect="postgres"),
        columns=columns or sorted({c.name.lower() for c in expression.find_all(exp.Column)}),
    )


def _parse_comparison(node: exp.Expression) -> CheckPredicate | None:
    """One comparison: column vs literal, or column vs column."""
    entry = _COMPARISONS.get(type(node))
    if entry is None:
        return None
    operator, is_lower = entry

    left = _column_name(node.this)
    right_value = _numeric_literal(node.expression)
    right_column = _column_name(node.expression)
    raw = node.sql(dialect="postgres")

    if left and right_value is not None:
        predicate = CheckPredicate(kind=CheckKind.COMPARISON, raw_sql=raw, columns=[left])
        if is_lower is True:
            predicate.min_value = right_value
        elif is_lower is False:
            predicate.max_value = right_value
        else:  # equality pins both ends
            predicate.min_value = predicate.max_value = right_value
        predicate.operator = operator
        return predicate

    if left and right_column:
        return CheckPredicate(
            kind=CheckKind.COLUMN_ORDER,
            raw_sql=raw,
            columns=[left, right_column],
            operator=operator,
        )

    return None


def _merge_range(a: CheckPredicate, b: CheckPredicate) -> CheckPredicate | None:
    """Fold ``col >= lo AND col <= hi`` into a single RANGE predicate."""
    if a.columns != b.columns or len(a.columns) != 1:
        return None
    if a.kind is not CheckKind.COMPARISON or b.kind is not CheckKind.COMPARISON:
        return None

    lower = a.min_value if a.min_value is not None else b.min_value
    upper = a.max_value if a.max_value is not None else b.max_value
    if lower is None or upper is None:
        return None

    return CheckPredicate(
        kind=CheckKind.RANGE,
        raw_sql=f"{a.raw_sql} AND {b.raw_sql}",
        columns=list(a.columns),
        min_value=lower,
        max_value=upper,
    )


def parse_check(expression: exp.Expression) -> CheckPredicate:
    """Interpret a single CHECK expression."""
    # col BETWEEN lo AND hi
    if isinstance(expression, exp.Between):
        column = _column_name(expression.this)
        low = _numeric_literal(expression.args.get("low"))
        high = _numeric_literal(expression.args.get("high"))
        if column and low is not None and high is not None:
            return CheckPredicate(
                kind=CheckKind.RANGE,
                raw_sql=expression.sql(dialect="postgres"),
                columns=[column],
                min_value=low,
                max_value=high,
            )
        return _unsupported(expression)

    # col IN ('a', 'b', ...)
    if isinstance(expression, exp.In):
        column = _column_name(expression.this)
        members = expression.args.get("expressions") or []
        if column and members and all(isinstance(m, exp.Literal) for m in members):
            return CheckPredicate(
                kind=CheckKind.IN_LIST,
                raw_sql=expression.sql(dialect="postgres"),
                columns=[column],
                values=[m.name for m in members],
            )
        return _unsupported(expression)

    # Conjunction: try to fold two one-sided comparisons into a range.
    if isinstance(expression, exp.And):
        left = parse_check(expression.this)
        right = parse_check(expression.expression)
        merged = _merge_range(left, right)
        if merged is not None:
            merged.raw_sql = expression.sql(dialect="postgres")
            return merged
        # A conjunction we cannot fold is kept whole; the generator will honour
        # whichever half it understands via the column's other predicates.
        if left.is_supported and right.is_supported and left.columns == right.columns:
            combined = CheckPredicate(
                kind=CheckKind.RANGE,
                raw_sql=expression.sql(dialect="postgres"),
                columns=list(left.columns),
                min_value=left.min_value if left.min_value is not None else right.min_value,
                max_value=left.max_value if left.max_value is not None else right.max_value,
            )
            if combined.min_value is not None or combined.max_value is not None:
                return combined
        return _unsupported(expression)

    # Parenthesised expression — unwrap and retry.
    if isinstance(expression, exp.Paren):
        inner = parse_check(expression.this)
        inner.raw_sql = expression.sql(dialect="postgres")
        return inner

    comparison = _parse_comparison(expression)
    if comparison is not None:
        return comparison

    return _unsupported(expression)


def parse_check_constraint(
    expression: exp.Expression, *, default_column: str | None = None
) -> CheckPredicate:
    """Public entry point. ``default_column`` scopes a column-level CHECK.

    A column-level ``CHECK (rating >= 1)`` may omit the column name in some
    dialects; when the parsed predicate names no column we attribute it to the
    column it was declared on.
    """
    predicate = parse_check(expression)
    if not predicate.columns and default_column:
        predicate.columns = [default_column]
    return predicate
