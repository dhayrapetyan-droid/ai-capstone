"""Row-level rules, and the safety of the expression interpreter.

The expression subset accepts text a language model wrote, so the rejection tests
matter as much as the arithmetic ones: this is the boundary that keeps
"never execute arbitrary Python" true in practice.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

from app.ddlparse import parse_ddl
from app.generation.rules import (
    ExpressionContext,
    UnsafeExpressionError,
    apply_relation_rules,
    compute_expression,
)
from app.models.plan import ColumnRelationRule, RelationRuleKind
from app.models.schema import SchemaModel

SIMPLE_DDL = """
CREATE TABLE parent (
    parent_id INTEGER PRIMARY KEY,
    price NUMERIC(10,2) NOT NULL
);
CREATE TABLE child (
    child_id INTEGER PRIMARY KEY,
    parent_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    subtotal NUMERIC(10,2),
    start_date DATE,
    end_date DATE,
    total INTEGER,
    used INTEGER,
    FOREIGN KEY (parent_id) REFERENCES parent (parent_id)
);
"""


@pytest.fixture(scope="module")
def schema() -> SchemaModel:
    return parse_ddl(SIMPLE_DDL)


@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    parent = pd.DataFrame(
        {"parent_id": [1, 2, 3], "price": [Decimal("10.00"), Decimal("2.50"), Decimal("7.25")]},
        dtype=object,
    )
    child = pd.DataFrame(
        {
            "child_id": [1, 2, 3, 4],
            "parent_id": [1, 2, 3, 1],
            "quantity": [2, 4, 1, 3],
            "subtotal": [None, None, None, None],
            "start_date": [dt.date(2024, 1, 10)] * 4,
            "end_date": [dt.date(2024, 3, 1), dt.date(2023, 1, 1), None, dt.date(2024, 6, 1)],
            "total": [10, 5, 8, 4],
            "used": [3, 9, 2, 7],
        },
        dtype=object,
    )
    return {"parent": parent, "child": child}


def _context(schema: SchemaModel, frames: dict[str, pd.DataFrame]) -> ExpressionContext:
    return ExpressionContext(
        frame=frames["child"], table=schema.table("child"), schema=schema, frames=frames
    )


# --------------------------------------------------------------------------- #
# Arithmetic
# --------------------------------------------------------------------------- #


def test_column_arithmetic(schema, frames) -> None:
    result = compute_expression("quantity * 2", _context(schema, frames))
    assert list(result) == [4, 8, 2, 6]


def test_foreign_key_dereference(schema, frames) -> None:
    """`parent.price` follows the foreign key into the parent row."""
    result = compute_expression("quantity * parent.price", _context(schema, frames))
    assert list(result) == [20.0, 10.0, 7.25, 30.0]


def test_all_four_operators(schema, frames) -> None:
    context = _context(schema, frames)
    assert list(compute_expression("total + used", context)) == [13, 14, 10, 11]
    assert list(compute_expression("total - used", context)) == [7, -4, 6, -3]
    assert list(compute_expression("total * used", context)) == [30, 45, 16, 28]
    assert list(compute_expression("total / used", context))[0] == pytest.approx(10 / 3)


def test_numeric_literals_and_negation(schema, frames) -> None:
    context = _context(schema, frames)
    assert list(compute_expression("quantity * 1.5", context)) == [3.0, 6.0, 1.5, 4.5]
    assert list(compute_expression("-quantity", context)) == [-2, -4, -1, -3]


def test_division_by_zero_yields_nan_rather_than_raising(schema, frames) -> None:
    frames["child"]["used"] = [0, 0, 0, 0]
    result = compute_expression("total / used", _context(schema, frames))
    assert result.isna().all() or (result == float("inf")).all()


# --------------------------------------------------------------------------- #
# Safety — everything below must be refused
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('rm -rf /')",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('x=1')",
        "quantity.__class__.__mro__",
        "[x for x in range(10)]",
        "lambda: 1",
        "quantity if total else used",
        "quantity > 1",
        "print(quantity)",
        "globals()",
        "quantity; total",
        "abs(quantity)",
        "'string literal'",
        "{'a': 1}",
        "total[0]",
    ],
)
def test_dangerous_expressions_are_rejected(schema, frames, expression: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        compute_expression(expression, _context(schema, frames))


def test_unknown_columns_are_rejected(schema, frames) -> None:
    with pytest.raises(UnsafeExpressionError, match="unknown column"):
        compute_expression("nonexistent * 2", _context(schema, frames))


def test_a_table_without_a_foreign_key_is_rejected(schema, frames) -> None:
    with pytest.raises(UnsafeExpressionError, match="no foreign key"):
        compute_expression("quantity * stranger.price", _context(schema, frames))


def test_syntax_errors_are_rejected(schema, frames) -> None:
    with pytest.raises(UnsafeExpressionError, match="could not parse"):
        compute_expression("quantity *", _context(schema, frames))


def test_nested_attribute_access_is_rejected(schema, frames) -> None:
    with pytest.raises(UnsafeExpressionError):
        compute_expression("a.b.c", _context(schema, frames))


# --------------------------------------------------------------------------- #
# Relation rules
# --------------------------------------------------------------------------- #


def _apply(schema, frames, rules) -> None:
    apply_relation_rules(
        frames["child"],
        rules,
        table=schema.table("child"),
        schema=schema,
        frames=frames,
        rng=__import__("numpy").random.default_rng(1),
    )


def test_order_rule_pushes_the_later_date_forward(schema, frames) -> None:
    _apply(
        schema,
        frames,
        [ColumnRelationRule(kind=RelationRuleKind.ORDER, columns=["start_date", "end_date"])],
    )
    child = frames["child"]
    both = child[child["start_date"].notna() & child["end_date"].notna()]
    for position in range(len(both)):
        assert both["end_date"].iloc[position] >= both["start_date"].iloc[position]


def test_order_rule_leaves_nulls_alone(schema, frames) -> None:
    _apply(
        schema,
        frames,
        [ColumnRelationRule(kind=RelationRuleKind.ORDER, columns=["start_date", "end_date"])],
    )
    assert frames["child"]["end_date"].iloc[2] is None


def test_less_or_equal_rule(schema, frames) -> None:
    _apply(
        schema,
        frames,
        [ColumnRelationRule(kind=RelationRuleKind.LESS_OR_EQUAL, columns=["used", "total"])],
    )
    child = frames["child"]
    for position in range(len(child)):
        assert child["used"].iloc[position] <= child["total"].iloc[position]


def test_not_equal_rule(schema, frames) -> None:
    frames["child"]["used"] = frames["child"]["total"].tolist()
    _apply(
        schema,
        frames,
        [ColumnRelationRule(kind=RelationRuleKind.NOT_EQUAL, columns=["total", "used"])],
    )
    child = frames["child"]
    assert not (child["total"] == child["used"]).all()


def test_conditional_null_rule(schema, frames) -> None:
    frames["child"]["status"] = ["done", "open", "done", "open"]
    _apply(
        schema,
        frames,
        [
            ColumnRelationRule(
                kind=RelationRuleKind.CONDITIONAL_NULL,
                columns=["end_date"],
                condition_column="status",
                condition_values=["done"],
            )
        ],
    )
    child = frames["child"]
    assert child["end_date"].iloc[1] is None
    assert child["end_date"].iloc[3] is None
    assert child["end_date"].iloc[0] is not None


def test_derived_rule_computes_across_a_foreign_key(schema, frames) -> None:
    _apply(
        schema,
        frames,
        [
            ColumnRelationRule(
                kind=RelationRuleKind.DERIVED,
                columns=["subtotal"],
                expression="quantity * parent.price",
            )
        ],
    )
    subtotals = [Decimal(str(v)) for v in frames["child"]["subtotal"]]
    assert subtotals == [
        Decimal("20.00"),
        Decimal("10.00"),
        Decimal("7.25"),
        Decimal("30.00"),
    ]


def test_an_unsafe_derived_rule_is_skipped_not_fatal(schema, frames) -> None:
    """A bad expression must degrade to a warning, never crash generation."""
    problems = apply_relation_rules(
        frames["child"],
        [
            ColumnRelationRule(
                kind=RelationRuleKind.DERIVED,
                columns=["subtotal"],
                expression="__import__('os').getcwd()",
            )
        ],
        table=schema.table("child"),
        schema=schema,
        frames=frames,
        rng=__import__("numpy").random.default_rng(1),
    )
    assert problems and "skipped" in problems[0]


def test_rules_naming_missing_columns_are_ignored(schema, frames) -> None:
    _apply(
        schema,
        frames,
        [ColumnRelationRule(kind=RelationRuleKind.ORDER, columns=["ghost", "phantom"])],
    )  # must not raise
