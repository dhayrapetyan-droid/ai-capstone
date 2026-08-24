"""The edit vocabulary: what it can say, and what it refuses to represent.

These are the constraints that keep an ``EditPlan`` convertible to a Gemini
response schema, plus the closed shape of the row filter — the one place where a
predicate could otherwise leak in as free text.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from app.models.edit import (
    FILTER_ARITY,
    EditOperation,
    EditOperationKind,
    EditPlan,
    FilterOp,
    RowFilter,
    UnexpressedEdit,
)


def _all_models() -> list[type[BaseModel]]:
    return [EditOperation, EditPlan, RowFilter, UnexpressedEdit]


# --------------------------------------------------------------------------- #
# Gemini response-schema constraints
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model", _all_models(), ids=lambda m: m.__name__)
def test_no_model_uses_a_dict_field(model: type[BaseModel]) -> None:
    """Gemini has no reliable free-form object support, so nothing may be a dict."""
    for name, field in model.model_fields.items():
        annotation = str(field.annotation)
        assert "dict" not in annotation.lower(), f"{model.__name__}.{name} is a dict"


@pytest.mark.parametrize("model", _all_models(), ids=lambda m: m.__name__)
def test_no_model_uses_decimal_or_date_objects(model: type[BaseModel]) -> None:
    """Floats and ISO strings only — the same rule the generation plan follows."""
    for name, field in model.model_fields.items():
        annotation = str(field.annotation)
        assert "Decimal" not in annotation, f"{model.__name__}.{name} uses Decimal"
        assert "datetime.date" not in annotation, f"{model.__name__}.{name} uses date"


def test_only_the_essential_fields_are_required() -> None:
    """A short `required` list is a short list of things the model can get wrong."""
    required = {n for n, f in EditOperation.model_fields.items() if f.is_required()}
    assert required == {"kind", "table"}

    assert not any(f.is_required() for f in EditPlan.model_fields.values())


def test_an_edit_plan_round_trips_through_json() -> None:
    """It has to survive the same serialisation the run history stores it with."""
    plan = EditPlan(
        interpretation="Raise menu prices.",
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_CONSTANT,
                table="orders",
                column="order_status",
                constant_value="Cancelled",
                filters=[
                    RowFilter(
                        column="order_date",
                        op=FilterOp.BETWEEN,
                        values=["2024-12-01", "2024-12-31"],
                    )
                ],
            )
        ],
        unexpressed=[UnexpressedEdit(request="make it prettier", reason="not expressible")],
    )
    restored = EditPlan.model_validate(plan.model_dump(mode="json"))
    assert restored == plan


# --------------------------------------------------------------------------- #
# Dates and prose
# --------------------------------------------------------------------------- #


def test_a_non_iso_date_is_rejected_at_the_boundary() -> None:
    """Caught here, rather than as a confusing failure deep in the generator."""
    with pytest.raises(ValidationError, match="ISO-8601"):
        EditOperation(
            kind=EditOperationKind.SET_DATE_RANGE,
            table="orders",
            column="order_date",
            date_min="31/12/2024",
        )


def test_an_empty_date_becomes_none_rather_than_an_empty_string() -> None:
    operation = EditOperation(
        kind=EditOperationKind.SET_DATE_RANGE, table="orders", column="order_date", date_max=""
    )
    assert operation.date_max is None


def test_prose_fields_are_length_capped() -> None:
    """A nine-table schema is close to the output-token budget already."""
    with pytest.raises(ValidationError):
        EditPlan(interpretation="x" * 401)
    with pytest.raises(ValidationError):
        EditOperation(
            kind=EditOperationKind.RESAMPLE_COLUMN, table="t", column="c", reason="x" * 201
        )


def test_a_null_rate_outside_zero_to_one_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EditOperation(
            kind=EditOperationKind.SET_NULL_RATE, table="t", column="c", null_rate=1.5
        )


# --------------------------------------------------------------------------- #
# Row filters
# --------------------------------------------------------------------------- #


def test_every_filter_operator_has_a_declared_arity() -> None:
    """A new operator without an arity would be accepted and never validated."""
    assert set(FILTER_ARITY) == set(FilterOp)


def test_a_filter_carries_only_literals() -> None:
    """No expression field anywhere: nothing here could be parsed or executed."""
    for name, field in RowFilter.model_fields.items():
        annotation = str(field.annotation)
        assert "Callable" not in annotation
        assert name in {"column", "op", "values"}


def test_filter_values_are_capped() -> None:
    with pytest.raises(ValidationError):
        RowFilter(column="c", op=FilterOp.IN, values=[str(i) for i in range(51)])


def test_an_operation_takes_a_bounded_number_of_filters() -> None:
    with pytest.raises(ValidationError):
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="t",
            column="c",
            filters=[RowFilter(column="c", op=FilterOp.EQ, values=["1"]) for _ in range(9)],
        )


# --------------------------------------------------------------------------- #
# Conveniences the UI relies on
# --------------------------------------------------------------------------- #


def test_target_names_a_column_or_falls_back_to_the_table() -> None:
    column_scoped = EditOperation(
        kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="price"
    )
    table_scoped = EditOperation(kind=EditOperationKind.SET_ROW_COUNT, table="menu", row_count=5)
    assert column_scoped.target == "menu.price"
    assert table_scoped.target == "menu"


def test_tables_are_listed_once_in_first_mentioned_order() -> None:
    plan = EditPlan(
        operations=[
            EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="a"),
            EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="orders", column="b"),
            EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="c"),
        ]
    )
    assert plan.tables == ["menu", "orders"]
    assert not plan.is_empty
    assert EditPlan().is_empty
