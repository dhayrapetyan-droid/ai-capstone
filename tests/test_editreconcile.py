"""What an edit is not allowed to do, and the audit trail that says so.

One test per row of the refusal table. Each asserts two things: that the refusal
happened with a usable reason, and — where data is involved — that nothing was
partially applied. A refusal that silently let half an operation through would be
worse than no refusal at all.
"""

from __future__ import annotations

import pytest

from app.generation.editreconcile import (
    editable_columns,
    reconcile_edit,
    refusal_reason,
)
from app.generation.heuristic import build_heuristic_plan
from app.models.edit import (
    EditOperation,
    EditOperationKind,
    EditPlan,
    FilterOp,
    RowFilter,
)
from app.models.plan import GenerationPlan, NumericDistribution, Strategy
from app.models.schema import SchemaModel

BASE_ROWS = 60


@pytest.fixture
def plan(restaurant_schema: SchemaModel) -> GenerationPlan:
    return build_heuristic_plan(restaurant_schema, BASE_ROWS)


def _reconcile(
    schema: SchemaModel, plan: GenerationPlan, *operations: EditOperation
):  # noqa: ANN202
    return reconcile_edit(
        EditPlan(operations=list(operations)), plan, schema, base_rows=BASE_ROWS
    )


def _refused(result, kind: EditOperationKind) -> object:  # noqa: ANN001
    return next(r for r in result.rejections if r.kind == str(kind))


# --------------------------------------------------------------------------- #
# The refusal table
# --------------------------------------------------------------------------- #


def test_a_primary_key_edit_is_refused(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Children sampled their foreign keys from these exact values."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="menu_id"
        ),
    )
    rejection = _refused(result, EditOperationKind.RESAMPLE_COLUMN)
    assert "primary key" in rejection.reason
    assert "dangling" in rejection.hint
    assert result.operations == []


def test_a_foreign_key_value_edit_is_refused_but_a_fanout_change_is_not(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """The one legal foreign-key edit re-samples from the same parent pool."""
    refused = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.RESAMPLE_COLUMN, table="orders", column="restaurant_id"
        ),
    )
    rejection = _refused(refused, EditOperationKind.RESAMPLE_COLUMN)
    assert "foreign key" in rejection.reason
    assert "restaurants" in rejection.hint

    allowed = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_FANOUT, table="orders", column="restaurant_id"
        ),
    )
    assert allowed.rejections == []
    assert allowed.targets == ["orders.restaurant_id"]


def test_a_rollup_edit_is_refused_and_names_the_column_to_edit_instead(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """orders.total_amount *is* the sum of its line items, not a value of its own."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_NUMERIC_RANGE,
            table="orders",
            column="total_amount",
            numeric=NumericDistribution(minimum=0.0, maximum=1.0),
        ),
    )
    rejection = _refused(result, EditOperationKind.SET_NUMERIC_RANGE)
    assert "computed from its child rows" in rejection.reason
    # The hint has to be actionable, not just a refusal.
    assert "order_items" in rejection.hint and "subtotal" in rejection.hint


def test_a_derived_column_edit_is_refused_and_points_at_its_inputs(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_NUMERIC_RANGE,
            table="order_items",
            column="subtotal",
            numeric=NumericDistribution(minimum=1.0, maximum=2.0),
        ),
    )
    rejection = _refused(result, EditOperationKind.SET_NUMERIC_RANGE)
    assert "computed from other columns" in rejection.reason
    assert "derived from" in rejection.hint


def test_a_unique_column_refuses_a_distribution_edit_but_allows_a_resample(
    library_schema: SchemaModel
) -> None:
    """Uniqueness-safe providers are fine; reshaping a distribution collides."""
    plan = build_heuristic_plan(library_schema, BASE_ROWS)
    unique = next(
        (t.name, c.name)
        for t in library_schema.tables
        for c in t.columns
        if c.is_unique and not c.is_primary_key and not t.foreign_key_for(c.name)
    )
    table, column = unique

    refused = _reconcile(
        library_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CATEGORICAL_WEIGHTS,
            table=table,
            column=column,
            allowed_values=["a", "b"],
        ),
    )
    assert "distinct values" in _refused(refused, EditOperationKind.SET_CATEGORICAL_WEIGHTS).reason

    allowed = _reconcile(
        library_schema,
        plan,
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table=table, column=column),
    )
    assert allowed.rejections == []


def test_a_null_rate_on_a_not_null_column_is_refused_rather_than_clamped(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """The reconciler would clamp it to zero, making the edit a silent no-op."""
    table = restaurant_schema.table("menu")
    not_null = next(
        c.name
        for c in table.columns
        if not c.nullable
        and not c.is_primary_key
        and not c.is_unique
        and not table.foreign_key_for(c.name)
    )
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_NULL_RATE,
            table="menu",
            column=not_null,
            null_rate=0.5,
        ),
    )
    assert "NOT NULL" in _refused(result, EditOperationKind.SET_NULL_RATE).reason


def test_a_constant_outside_the_allowed_values_is_refused(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Otherwise it validates as a violation, then gets randomly replaced."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="orders",
            column="order_status",
            constant_value="Teleported",
        ),
    )
    rejection = _refused(result, EditOperationKind.SET_CONSTANT)
    assert "not one of the values" in rejection.reason
    assert "Cancelled" in rejection.hint


def test_a_row_count_edit_is_refused_with_a_workaround(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Kept in the vocabulary so the request reaches the user as a refusal."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(kind=EditOperationKind.SET_ROW_COUNT, table="reviews", row_count=5),
    )
    rejection = _refused(result, EditOperationKind.SET_ROW_COUNT)
    assert "reviews" in rejection.reason
    assert "base row count" in rejection.hint


@pytest.mark.parametrize(
    ("table", "column", "expected"),
    [
        ("nope", "price", "no table named"),
        ("menu", "nope", "no column named"),
    ],
)
def test_an_unknown_target_is_refused(
    restaurant_schema: SchemaModel,
    plan: GenerationPlan,
    table: str,
    column: str,
    expected: str,
) -> None:
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table=table, column=column),
    )
    assert expected in result.rejections[0].reason


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #


def test_filtering_by_a_primary_key_is_allowed(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Reading a key to select rows is safe; only the *target* is restricted."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="orders",
            column="order_status",
            constant_value="Cancelled",
            filters=[RowFilter(column="order_id", op=FilterOp.LT, values=["10"])],
        ),
    )
    assert result.rejections == []
    assert result.targets == ["orders.order_status"]


@pytest.mark.parametrize(
    ("op", "values"),
    [
        (FilterOp.BETWEEN, ["1"]),
        (FilterOp.BETWEEN, ["1", "2", "3"]),
        (FilterOp.IN, []),
        (FilterOp.EQ, ["1", "2"]),
    ],
)
def test_a_filter_with_the_wrong_number_of_values_is_refused(
    restaurant_schema: SchemaModel,
    plan: GenerationPlan,
    op: FilterOp,
    values: list[str],
) -> None:
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="orders",
            column="order_status",
            constant_value="Cancelled",
            filters=[RowFilter(column="order_id", op=op, values=values)],
        ),
    )
    reason = result.rejections[0].reason
    assert reason.startswith(f"filter {op} on 'order_id' needs")


def test_a_filter_on_an_unknown_column_is_refused(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.RESAMPLE_COLUMN,
            table="orders",
            column="order_status",
            filters=[RowFilter(column="nope", op=FilterOp.EQ, values=["1"])],
        ),
    )
    assert "not a column of" in result.rejections[0].reason


@pytest.mark.parametrize(
    "kind",
    [
        EditOperationKind.SET_FANOUT,
        EditOperationKind.SET_SEMANTIC_TYPE,
        EditOperationKind.SET_VALUE_POOL,
        EditOperationKind.SET_NULL_RATE,
    ],
)
def test_whole_column_operations_refuse_a_row_filter(
    restaurant_schema: SchemaModel, plan: GenerationPlan, kind: EditOperationKind
) -> None:
    """These change what a column *means*, which is not a per-row idea."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=kind,
            table="orders",
            column="delivery_address",
            filters=[RowFilter(column="order_id", op=FilterOp.LT, values=["5"])],
        ),
    )
    assert "not a subset of rows" in result.rejections[0].reason


# --------------------------------------------------------------------------- #
# Audit invariants
# --------------------------------------------------------------------------- #


def test_every_operation_lands_in_operations_or_rejections(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """The no-silent-drop invariant."""
    operations = [
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="price"),
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="menu_id"),
        EditOperation(kind=EditOperationKind.SET_ROW_COUNT, table="menu", row_count=5),
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="nope", column="x"),
        EditOperation(
            kind=EditOperationKind.RESAMPLE_COLUMN, table="customers", column="city"
        ),
    ]
    result = _reconcile(restaurant_schema, plan, *operations)
    assert len(result.operations) + len(result.rejections) == len(operations)


def test_the_caller_s_plan_is_never_mutated(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    before = plan.model_dump(mode="json")
    _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_NUMERIC_RANGE,
            table="menu",
            column="price",
            numeric=NumericDistribution(minimum=1.0, maximum=2.0),
        ),
    )
    assert plan.model_dump(mode="json") == before


def test_casing_is_canonicalised_against_the_schema(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """The audit trail should agree with the schema, not with the model's casing."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(kind=EditOperationKind.RESAMPLE_COLUMN, table="MENU", column="Price"),
    )
    assert result.targets == ["menu.price"]


# --------------------------------------------------------------------------- #
# Reconciliation still owns the schema
# --------------------------------------------------------------------------- #


def test_a_range_beyond_a_check_constraint_is_clamped_not_refused(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """An edit reuses the generator's own safety layer, corrections included."""
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_NUMERIC_RANGE,
            table="reviews",
            column="rating",
            numeric=NumericDistribution(minimum=1.0, maximum=10.0),
        ),
    )
    assert result.rejections == []
    assert result.plan.table("reviews").column("rating").numeric.maximum == 5.0
    assert any("CHECK" in c.reason for c in result.corrections)


def test_a_constant_on_an_enum_column_survives_reconciliation(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Said as CONSTANT the reconciler flips the strategy back and the edit vanishes.

    A constant on a column with a fixed value set is a categorical with one
    member, which is a claim the reconciler agrees with.
    """
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="orders",
            column="order_status",
            constant_value="Cancelled",
        ),
    )
    column_plan = result.plan.table("orders").column("order_status")
    assert column_plan.strategy is Strategy.CATEGORICAL
    assert column_plan.allowed_values == ["Cancelled"]


def test_a_filtered_operation_leaves_the_stored_plan_alone(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """The plan still has to describe the rows the edit did not select."""
    before = plan.table("orders").column("payment_method").model_dump(mode="json")
    result = _reconcile(
        restaurant_schema,
        plan,
        EditOperation(
            kind=EditOperationKind.SET_CONSTANT,
            table="orders",
            column="payment_method",
            constant_value="Cash",
            filters=[RowFilter(column="order_id", op=FilterOp.LT, values=["5"])],
        ),
    )
    assert result.targets == ["orders.payment_method"]
    after = result.plan.table("orders").column("payment_method").model_dump(mode="json")
    assert after == before


# --------------------------------------------------------------------------- #
# What the prompt is allowed to offer
# --------------------------------------------------------------------------- #


def test_editable_columns_excludes_everything_the_reconciler_would_refuse(
    restaurant_schema: SchemaModel, plan: GenerationPlan
) -> None:
    """Computed before the call, so the model is rarely refused for asking."""
    editable = editable_columns(restaurant_schema, plan)
    flat = {f"{t}.{c}" for t, columns in editable.items() for c in columns}

    for excluded in [
        "menu.menu_id",  # primary key
        "orders.restaurant_id",  # foreign key
        "orders.total_amount",  # rollup
        "order_items.subtotal",  # derived
        "customers.email",  # unique
    ]:
        assert excluded not in flat

    assert "menu.price" in flat
    assert "orders.order_status" in flat


def test_editable_columns_agrees_with_refusal_reason(
    sample_schema: SchemaModel
) -> None:
    """One source of truth: the prompt and the enforcement cannot drift apart."""
    plan = build_heuristic_plan(sample_schema, BASE_ROWS)
    editable = editable_columns(sample_schema, plan)

    for table in sample_schema.tables:
        allowed = set(editable.get(table.name, []))
        for column in table.columns:
            refused = refusal_reason(sample_schema, plan, table.name, column.name)
            assert (column.name in allowed) is (refused is None)
