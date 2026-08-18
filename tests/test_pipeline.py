"""The end-to-end generation workflow, and the Gemini value-pool call.

Everything here runs offline: Gemini is injected as a fake, so the pipeline is
exercised in both its online and its degraded paths without a network call.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.errors import GenerationValidationError, LLMError
from app.generation.heuristic import build_heuristic_plan
from app.generation.pipeline import generate
from app.generation.valuepool import (
    ValuePool,
    ValuePoolResponse,
    clear_cache,
    collect_pool_requests,
    generate_value_pools,
)
from app.llm.fake import FakeLLMClient
from app.models.plan import Strategy
from app.models.schema import SchemaModel

SETTINGS = Settings(postgres_password="x", postgres_ro_password="x")

OFFLINE = FakeLLMClient(is_available=False)


@pytest.fixture(autouse=True)
def _clear_pool_cache() -> None:
    clear_cache()


# --------------------------------------------------------------------------- #
# The whole workflow
# --------------------------------------------------------------------------- #


def test_pipeline_produces_valid_data_offline(sample_schema: SchemaModel) -> None:
    """Parse -> plan -> generate -> validate, with no credentials at all."""
    outcome = generate(
        sample_schema, base_rows=150, client=OFFLINE, settings=SETTINGS
    )

    assert outcome.is_valid, outcome.report.summary()
    assert outcome.planning.used_fallback
    assert set(outcome.frames) == set(sample_schema.table_names)
    assert outcome.total_rows > 0
    assert outcome.repair_passes == 0


def test_pipeline_uses_a_gemini_plan_when_available(company_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(company_schema, 120)
    plan.dataset_description = "A software company across Yerevan and Berlin."
    client = FakeLLMClient(
        responses={
            "GenerationPlan": plan,
            "ValuePoolResponse": ValuePoolResponse(pools=[]),
        }
    )

    outcome = generate(
        company_schema,
        instructions="Employees from Armenia and Germany.",
        base_rows=120,
        client=client,
        settings=SETTINGS,
    )

    assert outcome.is_valid, outcome.report.summary()
    assert not outcome.planning.used_fallback
    assert outcome.plan.dataset_description.startswith("A software company")


def test_pipeline_reports_row_counts_and_order(library_schema: SchemaModel) -> None:
    outcome = generate(library_schema, base_rows=100, client=OFFLINE, settings=SETTINGS)

    assert set(outcome.row_counts) == set(library_schema.table_names)
    assert set(outcome.order) == set(library_schema.table_names)
    for table_plan in outcome.plan.tables:
        assert outcome.row_counts[table_plan.table] == table_plan.row_count


def test_pipeline_is_reproducible(company_schema: SchemaModel) -> None:
    first = generate(company_schema, base_rows=100, seed=5, client=OFFLINE, settings=SETTINGS)
    second = generate(company_schema, base_rows=100, seed=5, client=OFFLINE, settings=SETTINGS)

    import pandas as pd

    for name, frame in first.frames.items():
        pd.testing.assert_frame_equal(frame, second.frames[name])


def test_an_unsatisfiable_rule_is_dropped_during_reconciliation(
    company_schema: SchemaModel,
) -> None:
    """With one employee, `reviewer_id != employee_id` cannot hold.

    Both foreign keys must point at the only row, so the rule is dropped while
    planning rather than failing validation and then repairing in circles.
    """
    plan = build_heuristic_plan(company_schema, 50)
    plan.table("employees").row_count = 1

    client = FakeLLMClient(
        responses={"GenerationPlan": plan, "ValuePoolResponse": ValuePoolResponse(pools=[])}
    )

    outcome = generate(
        company_schema, base_rows=50, client=client, settings=SETTINGS, strict=True
    )

    assert outcome.is_valid, outcome.report.summary()
    assert any(
        "only 1 row" in correction.reason for correction in outcome.planning.corrections
    )
    reviews = outcome.frames["performance_reviews"]
    assert (reviews["employee_id"] == reviews["reviewer_id"]).all()


def test_non_strict_mode_returns_the_report_instead_of_raising(
    company_schema: SchemaModel,
) -> None:
    outcome = generate(
        company_schema, base_rows=60, client=OFFLINE, settings=SETTINGS, strict=False
    )
    assert outcome.report is not None


def test_generation_validation_error_carries_detail() -> None:
    error = GenerationValidationError("failed", detail="a\nb")
    assert error.hint and "seed" in error.hint


# --------------------------------------------------------------------------- #
# Value pools
# --------------------------------------------------------------------------- #


def test_no_pools_are_requested_when_the_plan_asks_for_none(
    company_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(company_schema, 100)
    assert collect_pool_requests(plan, company_schema) == []

    client = FakeLLMClient(responses={})
    assert generate_value_pools(plan, company_schema, client=client, settings=SETTINGS) == {}
    assert client.calls == [], "no request should be made when nothing needs a pool"


def test_pool_requests_are_collected_and_deduplicated(
    restaurant_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(restaurant_schema, 100)
    menu = plan.table("menu").column("item_name")
    menu.strategy = Strategy.LLM_POOL
    menu.pool_key = "dish_names"
    description = plan.table("menu").column("description")
    description.strategy = Strategy.LLM_POOL
    description.pool_key = "dish_names"  # same pool, requested once

    requests = collect_pool_requests(plan, restaurant_schema)
    assert [r.key for r in requests] == ["dish_names"]
    assert requests[0].table == "menu"


def test_pools_are_returned_cleaned_and_deduplicated(
    restaurant_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(restaurant_schema, 100)
    column = plan.table("menu").column("item_name")
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "dish_names"

    client = FakeLLMClient(
        responses={
            "ValuePoolResponse": ValuePoolResponse(
                pools=[
                    ValuePool(
                        key="dish_names",
                        values=["  Lahmajun ", "Dolma", "Dolma", "", "Khorovats"],
                    ),
                    ValuePool(key="unrequested", values=["ignored"]),
                ]
            )
        }
    )

    pools = generate_value_pools(plan, restaurant_schema, client=client, settings=SETTINGS)

    assert pools == {"dish_names": ["Lahmajun", "Dolma", "Khorovats"]}
    assert "unrequested" not in pools


def test_pool_values_are_truncated_to_the_column_width(
    restaurant_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(restaurant_schema, 100)
    column = plan.table("restaurants").column("name")  # VARCHAR(255)
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "restaurant_names"

    client = FakeLLMClient(
        responses={
            "ValuePoolResponse": ValuePoolResponse(
                pools=[ValuePool(key="restaurant_names", values=["x" * 400])]
            )
        }
    )

    pools = generate_value_pools(plan, restaurant_schema, client=client, settings=SETTINGS)
    assert len(pools["restaurant_names"][0]) == 255


def test_pools_degrade_to_empty_when_gemini_fails(restaurant_schema: SchemaModel) -> None:
    """A failed pool call must not fail the run; Faker takes over."""
    plan = build_heuristic_plan(restaurant_schema, 100)
    column = plan.table("menu").column("item_name")
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "dish_names"

    client = FakeLLMClient(
        responses={"ValuePoolResponse": ValuePoolResponse(pools=[])},
        error=LLMError("pool service unavailable"),
    )

    assert generate_value_pools(plan, restaurant_schema, client=client, settings=SETTINGS) == {}


def test_pools_are_cached_between_calls(restaurant_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(restaurant_schema, 100)
    column = plan.table("menu").column("item_name")
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "dish_names"

    client = FakeLLMClient(
        responses={
            "ValuePoolResponse": ValuePoolResponse(
                pools=[ValuePool(key="dish_names", values=["Dolma"])]
            )
        }
    )

    first = generate_value_pools(plan, restaurant_schema, client=client, settings=SETTINGS)
    second = generate_value_pools(plan, restaurant_schema, client=client, settings=SETTINGS)

    assert first == second
    assert len(client.prompts_for("ValuePoolResponse")) == 1, "the second call should be cached"


def test_a_pooled_column_uses_the_pool_values(restaurant_schema: SchemaModel) -> None:
    """End to end: a pool reaches the generated rows."""
    plan = build_heuristic_plan(restaurant_schema, 80)
    column = plan.table("menu").column("item_name")
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "dish_names"

    client = FakeLLMClient(
        responses={
            "GenerationPlan": plan,
            "ValuePoolResponse": ValuePoolResponse(
                pools=[
                    ValuePool(key="dish_names", values=["Lahmajun", "Dolma", "Khorovats"])
                ]
            ),
        }
    )

    outcome = generate(
        restaurant_schema, base_rows=80, client=client, settings=SETTINGS
    )

    assert outcome.pool_keys == ["dish_names"]
    values = set(outcome.frames["menu"]["item_name"].dropna().tolist())
    assert values <= {"Lahmajun", "Dolma", "Khorovats"}
    assert outcome.is_valid


def test_a_pooled_column_falls_back_to_faker_without_gemini(
    restaurant_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(restaurant_schema, 80)
    column = plan.table("menu").column("item_name")
    column.strategy = Strategy.LLM_POOL
    column.pool_key = "dish_names"

    client = FakeLLMClient(responses={"GenerationPlan": plan}, is_available=False)
    outcome = generate(restaurant_schema, base_rows=80, client=client, settings=SETTINGS)

    assert outcome.pool_keys == []
    assert outcome.frames["menu"]["item_name"].notna().all()
    assert outcome.is_valid
