"""The claims that justify natural-language editing.

Two groups matter most. **Locality**: data the edit did not name comes back
byte-identical, which is the whole difference between editing and regenerating.
**Cascade correctness**: everything that depends on what changed is recomputed,
so the arithmetic a reviewer checks first still reconciles.

Everything here runs offline — the socket guard in ``conftest`` makes an
accidental live call fail immediately — using ``FakeLLMClient`` or a ready-made
``EditPlan`` that skips the model entirely.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from app.generation.editor import build_mask, edit_dataset
from app.generation.pipeline import GenerationOutcome, generate
from app.generation.rng import column_rng, stable_key
from app.llm.fake import FakeLLMClient
from app.models.edit import (
    EditOperation,
    EditOperationKind,
    EditPlan,
    FilterOp,
    RowFilter,
)
from app.models.plan import NumericDistribution
from app.models.schema import SchemaModel

BASE_ROWS = 60


@pytest.fixture
def offline_client() -> FakeLLMClient:
    return FakeLLMClient(is_available=False)


@pytest.fixture
def restaurant_data(
    restaurant_schema: SchemaModel, offline_client: FakeLLMClient
) -> GenerationOutcome:
    outcome = generate(
        restaurant_schema,
        base_rows=BASE_ROWS,
        client=offline_client,
        strict=False,
    )
    assert outcome.is_valid, outcome.report.summary()
    return outcome


def _snapshot(outcome: GenerationOutcome) -> dict[str, pd.DataFrame]:
    return {name: frame.copy(deep=True) for name, frame in outcome.frames.items()}


def _price_edit(low: float = 200.0, high: float = 400.0) -> EditPlan:
    return EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_NUMERIC_RANGE,
                table="menu",
                column="price",
                numeric=NumericDistribution(minimum=low, maximum=high),
            )
        ]
    )


def _apply(
    schema: SchemaModel,
    outcome: GenerationOutcome,
    edit: EditPlan,
    client: FakeLLMClient,
    **kwargs: object,
):  # noqa: ANN202
    return edit_dataset(
        schema,
        outcome.frames,
        outcome.plan,
        edit_plan=edit,
        base_rows=BASE_ROWS,
        client=client,
        **kwargs,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# Locality
# --------------------------------------------------------------------------- #


def test_untouched_tables_are_byte_identical(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """The difference between editing and regenerating, stated as a test."""
    before = _snapshot(restaurant_data)
    result = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)

    cascade = {"menu", "order_items", "orders"}
    for name in set(before) - cascade:
        pd.testing.assert_frame_equal(before[name], result.frames[name])


def test_untouched_columns_of_the_edited_table_are_byte_identical(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """The stronger claim: locality holds inside the edited table too."""
    before = _snapshot(restaurant_data)
    result = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)

    for column in before["menu"].columns:
        if column == "price":
            continue
        pd.testing.assert_series_equal(before["menu"][column], result.frames["menu"][column])

    assert not before["menu"]["price"].equals(result.frames["menu"]["price"])


def test_the_edited_column_respects_its_new_bounds(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    result = _apply(
        restaurant_schema, restaurant_data, _price_edit(200.0, 400.0), offline_client
    )
    prices = [Decimal(str(v)) for v in result.frames["menu"]["price"] if v is not None]
    assert min(prices) >= Decimal("200")
    assert max(prices) <= Decimal("400")


def test_a_check_constrained_range_is_clamped_by_the_schema(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """``rating NUMERIC(3,2)`` permits 9.99; the CHECK caps it at 5."""
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_NUMERIC_RANGE,
                table="reviews",
                column="rating",
                numeric=NumericDistribution(minimum=1.0, maximum=10.0),
            )
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)
    ratings = [Decimal(str(v)) for v in result.frames["reviews"]["rating"] if v is not None]
    assert max(ratings) <= Decimal("5")
    assert result.is_valid


# --------------------------------------------------------------------------- #
# Cascade correctness
# --------------------------------------------------------------------------- #


def test_a_rollup_is_recomputed_after_a_child_edit(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """The money test: two hops, and the arithmetic still adds up.

    ``menu.price`` -> ``order_items.subtotal`` (derived across a foreign key) ->
    ``orders.total_amount`` (a rollup of those subtotals). If either hop were
    missed the data would look plausible and reconcile to nothing.
    """
    result = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)

    assert result.changed == ["menu.price"]
    assert result.recomputed == ["order_items.subtotal", "orders.total_amount"]

    items, menu, orders = (
        result.frames["order_items"],
        result.frames["menu"],
        result.frames["orders"],
    )
    price = dict(zip(menu["menu_id"], menu["price"], strict=True))

    for _, row in items.iterrows():
        expected = Decimal(str(row["quantity"])) * Decimal(str(price[row["menu_id"]]))
        assert abs(Decimal(str(row["subtotal"])) - expected) <= Decimal("0.01")

    sums = items.groupby("order_id")["subtotal"].apply(
        lambda values: sum(Decimal(str(v)) for v in values)
    )
    for _, row in orders.iterrows():
        expected = sums.get(row["order_id"], Decimal("0"))
        assert abs(Decimal(str(row["total_amount"])) - expected) <= Decimal("0.01")


def test_the_dataset_is_still_valid_after_an_edit(
    sample_schema: SchemaModel, offline_client: FakeLLMClient
) -> None:
    """Across all three shipped schemas, including the one with a cycle."""
    from app.generation.editreconcile import editable_columns

    outcome = generate(
        sample_schema, base_rows=BASE_ROWS, client=offline_client, strict=False
    )
    editable = editable_columns(sample_schema, outcome.plan)
    table = next(iter(editable))
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.RESAMPLE_COLUMN,
                table=table,
                column=editable[table][0],
            )
        ]
    )
    result = _apply(sample_schema, outcome, edit, offline_client)
    assert result.is_valid, result.report.summary()
    assert result.changed_anything


def test_a_fanout_edit_keeps_every_foreign_key_pointing_at_a_real_parent(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """Values are drawn from the parent frame, so dangling is impossible."""
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_FANOUT,
                table="orders",
                column="restaurant_id",
                fanout="ZIPF",
                cover_all_parents=True,
            )
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)

    parents = set(result.frames["restaurants"]["restaurant_id"])
    assigned = [v for v in result.frames["orders"]["restaurant_id"] if v is not None]
    assert set(assigned) <= parents
    assert result.is_valid, result.report.summary()


# --------------------------------------------------------------------------- #
# Filtered edits
# --------------------------------------------------------------------------- #


def test_a_filtered_edit_leaves_unmatched_rows_untouched(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """The RowFilter claim, plus the dtype trap that a naive .loc write falls into."""
    before = _snapshot(restaurant_data)
    table = restaurant_schema.table("orders")
    filters = [RowFilter(column="order_id", op=FilterOp.LTE, values=["10"])]

    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_CONSTANT,
                table="orders",
                column="order_status",
                constant_value="Cancelled",
                filters=filters,
            )
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)

    mask = build_mask(result.frames["orders"], table, filters)
    assert mask.any(), "the fixture should contain matching rows"
    assert result.rows_changed == int(mask.sum())

    after = result.frames["orders"]
    assert set(after.loc[mask, "order_status"].dropna()) == {"Cancelled"}
    pd.testing.assert_series_equal(
        before["orders"].loc[~mask, "order_status"], after.loc[~mask, "order_status"]
    )
    # A partial .loc assignment lets pandas re-infer the dtype, which is how an
    # integer column silently becomes float64 and then fails type validation.
    assert after["order_status"].dtype == object
    assert result.is_valid, result.report.summary()


def test_a_filter_matching_nothing_changes_nothing_and_says_so(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    before = _snapshot(restaurant_data)
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.SET_CONSTANT,
                table="orders",
                column="order_status",
                constant_value="Cancelled",
                filters=[RowFilter(column="order_id", op=FilterOp.GT, values=["999999"])],
            )
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)

    assert result.changed == []
    assert not result.changed_anything
    assert any("matched no rows" in warning for warning in result.warnings)
    for name, frame in before.items():
        pd.testing.assert_frame_equal(frame, result.frames[name])


def test_a_filter_on_a_missing_column_selects_nothing_rather_than_everything(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    """Silently widening an edit to the whole table is the worse failure."""
    table = restaurant_schema.table("orders")
    mask = build_mask(
        restaurant_data.frames["orders"],
        table,
        [RowFilter(column="not_a_column", op=FilterOp.EQ, values=["1"])],
    )
    assert not mask.any()


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_the_same_edit_twice_produces_identical_data(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    first = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)
    second = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)
    for name, frame in first.frames.items():
        pd.testing.assert_frame_equal(frame, second.frames[name])


def test_a_new_revision_resamples_only_the_target_and_its_cascade(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """What makes "no, generate that differently" work."""
    first = _apply(
        restaurant_schema, restaurant_data, _price_edit(), offline_client, revision=1
    )
    second = _apply(
        restaurant_schema, restaurant_data, _price_edit(), offline_client, revision=2
    )

    assert not first.frames["menu"]["price"].equals(second.frames["menu"]["price"])
    for column in first.frames["menu"].columns:
        if column != "price":
            pd.testing.assert_series_equal(
                first.frames["menu"][column], second.frames["menu"][column]
            )
    pd.testing.assert_frame_equal(
        first.frames["customers"], second.frames["customers"]
    )


def test_operation_order_does_not_affect_the_result(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """The sharpest test of content-keyed substreams.

    With draw-order-keyed randomness, adding or reordering an operation would
    shift another one's values. Keying on ``(seed, table, column, revision)``
    means the two streams were never related.
    """
    first = EditOperation(
        kind=EditOperationKind.SET_NUMERIC_RANGE,
        table="menu",
        column="price",
        numeric=NumericDistribution(minimum=10.0, maximum=50.0),
    )
    second = EditOperation(
        kind=EditOperationKind.RESAMPLE_COLUMN, table="customers", column="city"
    )

    forward = _apply(
        restaurant_schema, restaurant_data, EditPlan(operations=[first, second]), offline_client
    )
    reverse = _apply(
        restaurant_schema, restaurant_data, EditPlan(operations=[second, first]), offline_client
    )
    for name, frame in forward.frames.items():
        pd.testing.assert_frame_equal(frame, reverse.frames[name])


def test_stable_key_is_stable_across_processes() -> None:
    """Fails loudly if anyone swaps blake2b for the builtin ``hash()``.

    Python salts string hashing per process, so ``hash()`` would make every edit
    irreproducible after a restart — a bug that would only show up in a demo.
    """
    assert stable_key("menu", "price") == 6616553721828404964
    assert stable_key("MENU", "Price") == stable_key("menu", "price")
    # The separator is a character no SQL identifier can contain, so these two
    # cannot collide.
    assert stable_key("a", "b_c") != stable_key("a_b", "c")


def test_substreams_for_different_columns_are_independent() -> None:
    same = column_rng(seed=1, table="menu", column="price").random(5)
    again = column_rng(seed=1, table="menu", column="price").random(5)
    other = column_rng(seed=1, table="customers", column="city").random(5)
    assert (same == again).all()
    assert not (same == other).any()


def test_editing_twice_at_the_same_revision_keeps_rollups_stable(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """Decimal quantisation has to be idempotent, or a rollup would drift."""
    once = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)
    twice = edit_dataset(
        restaurant_schema,
        once.frames,
        once.plan,
        edit_plan=EditPlan(
            operations=[
                EditOperation(
                    kind=EditOperationKind.RESAMPLE_COLUMN,
                    table="customers",
                    column="city",
                )
            ]
        ),
        base_rows=BASE_ROWS,
        client=offline_client,
    )
    pd.testing.assert_series_equal(
        once.frames["orders"]["total_amount"], twice.frames["orders"]["total_amount"]
    )


# --------------------------------------------------------------------------- #
# Inputs are not mutated
# --------------------------------------------------------------------------- #


def test_the_caller_s_frames_are_untouched_by_default(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """What makes Undo a pop rather than a regeneration."""
    before = _snapshot(restaurant_data)
    result = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)

    for name, frame in before.items():
        pd.testing.assert_frame_equal(frame, restaurant_data.frames[name])
    assert result.frames["menu"] is not restaurant_data.frames["menu"]


def test_the_caller_s_plan_is_untouched(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    before = restaurant_data.plan.model_dump(mode="json")
    _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)
    assert restaurant_data.plan.model_dump(mode="json") == before


# --------------------------------------------------------------------------- #
# Refusals reach the outcome
# --------------------------------------------------------------------------- #


def test_a_refused_edit_changes_nothing_and_is_reported(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    before = _snapshot(restaurant_data)
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="menu_id"
            )
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)

    assert result.changed == []
    assert len(result.rejections) == 1
    assert "primary key" in result.rejections[0].reason
    for name, frame in before.items():
        pd.testing.assert_frame_equal(frame, result.frames[name])


def test_a_partly_refused_edit_still_applies_the_rest(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """Partial success is the interesting case, so it must not be all-or-nothing."""
    edit = EditPlan(
        operations=[
            EditOperation(
                kind=EditOperationKind.RESAMPLE_COLUMN, table="menu", column="menu_id"
            ),
            *_price_edit().operations,
        ]
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)

    assert result.changed == ["menu.price"]
    assert len(result.rejections) == 1
    assert result.is_valid


def test_unexpressed_requests_survive_to_the_outcome(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """A vocabulary gap the model reported must never be swallowed."""
    from app.models.edit import UnexpressedEdit

    edit = EditPlan(
        operations=[],
        unexpressed=[
            UnexpressedEdit(request="make the Berlin restaurants pricier", reason="needs a join")
        ],
    )
    result = _apply(restaurant_schema, restaurant_data, edit, offline_client)
    assert [u.request for u in result.unexpressed] == [
        "make the Berlin restaurants pricier"
    ]


# --------------------------------------------------------------------------- #
# The Gemini seam
# --------------------------------------------------------------------------- #


def test_an_edit_plan_is_requested_from_gemini_at_the_precise_temperature(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    from app.config import get_settings

    settings = get_settings()
    client = FakeLLMClient(responses={"EditPlan": _price_edit()})

    result = edit_dataset(
        restaurant_schema,
        restaurant_data.frames,
        restaurant_data.plan,
        instruction="Raise menu prices",
        base_rows=BASE_ROWS,
        client=client,
        settings=settings,
    )

    assert len(client.prompts_for("EditPlan")) == 1
    assert client.calls[-1].temperature == settings.precise_temperature
    assert result.changed == ["menu.price"]
    assert not result.planning.used_fallback


def test_the_prompt_contains_no_data_values(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    """"No data, ever" — the same invariant the generation planner holds."""
    client = FakeLLMClient(responses={"EditPlan": EditPlan()})
    edit_dataset(
        restaurant_schema,
        restaurant_data.frames,
        restaurant_data.plan,
        instruction="Raise menu prices",
        base_rows=BASE_ROWS,
        client=client,
    )
    prompt = client.prompts_for("EditPlan")[0]

    assert "menu.price" in prompt
    for value in restaurant_data.frames["menu"]["item_name"].dropna().head(20):
        assert str(value) not in prompt


def test_the_prompt_omits_columns_an_edit_could_never_target(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    client = FakeLLMClient(responses={"EditPlan": EditPlan()})
    edit_dataset(
        restaurant_schema,
        restaurant_data.frames,
        restaurant_data.plan,
        instruction="anything",
        base_rows=BASE_ROWS,
        client=client,
    )
    prompt = client.prompts_for("EditPlan")[0]

    for excluded in ["menu.menu_id", "orders.total_amount", "order_items.subtotal"]:
        assert excluded not in prompt


def test_a_supplied_edit_plan_skips_the_model_entirely(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    client = FakeLLMClient(responses={"EditPlan": EditPlan()})
    _apply(restaurant_schema, restaurant_data, _price_edit(), client)
    assert client.calls == []


def test_gemini_failure_degrades_instead_of_raising(
    restaurant_schema: SchemaModel, restaurant_data: GenerationOutcome
) -> None:
    """A demo survives an expired credential; it does not lose the dataset."""
    from app.errors import LLMError

    client = FakeLLMClient(error=LLMError("quota exhausted"))
    result = edit_dataset(
        restaurant_schema,
        restaurant_data.frames,
        restaurant_data.plan,
        instruction="menu.price between 20 and 90",
        base_rows=BASE_ROWS,
        client=client,
    )
    assert result.planning.used_fallback
    assert "quota exhausted" in (result.planning.fallback_reason or "")
    # The offline parser understood this one, so the edit still landed.
    assert result.changed == ["menu.price"]


def test_offline_an_unparseable_instruction_is_reported_not_ignored(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """Honest about what a regex cannot do, rather than approximating."""
    before = _snapshot(restaurant_data)
    result = edit_dataset(
        restaurant_schema,
        restaurant_data.frames,
        restaurant_data.plan,
        instruction="make it feel more Armenian",
        base_rows=BASE_ROWS,
        client=offline_client,
    )
    assert result.changed == []
    assert len(result.unexpressed) == 1
    assert "offline mode" in result.unexpressed[0].reason
    for name, frame in before.items():
        pd.testing.assert_frame_equal(frame, result.frames[name])


# --------------------------------------------------------------------------- #
# Outcome shape the UI depends on
# --------------------------------------------------------------------------- #


def test_the_outcome_reports_the_tables_it_changed_in_order(
    restaurant_schema: SchemaModel,
    restaurant_data: GenerationOutcome,
    offline_client: FakeLLMClient,
) -> None:
    """Drives the preview auto-select, so the demo lands on what just changed."""
    result = _apply(restaurant_schema, restaurant_data, _price_edit(), offline_client)
    assert result.tables_changed == ["menu", "order_items", "orders"]
    assert result.row_counts == {n: len(f) for n, f in result.frames.items()}
    assert result.total_rows == sum(result.row_counts.values())
