"""Planner tests. No network: Gemini is injected as a fake.

The planner's contract is that it *always* returns an executable plan — from
Gemini when possible, from heuristics otherwise — unless the caller explicitly
forbids the fallback.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.errors import LLMError, VertexAuthError
from app.generation.heuristic import build_heuristic_plan
from app.generation.planner import (
    build_user_prompt,
    load_system_instruction,
    plan_generation,
)
from app.llm.fake import FakeLLMClient
from app.models.plan import GenerationPlan, SemanticType, Strategy
from app.models.schema import SchemaModel

SETTINGS = Settings(postgres_password="x", postgres_ro_password="x")


def _fake_returning(plan: GenerationPlan) -> FakeLLMClient:
    return FakeLLMClient(responses={"GenerationPlan": plan})


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #


def test_prompt_carries_schema_instructions_and_row_count(
    company_schema: SchemaModel,
) -> None:
    prompt = build_user_prompt(company_schema, "Employees from Armenia and Germany.", 750)

    assert "employees" in prompt
    assert "employment_status" in prompt
    assert "Employees from Armenia and Germany." in prompt
    assert "750" in prompt
    assert "7 tables" in prompt


def test_prompt_contains_only_metadata(sample_schema: SchemaModel) -> None:
    """Structure is sent; data never is."""
    prompt = build_user_prompt(sample_schema, "anything", 1000)
    for leak in ("INSERT", "SELECT", "AUTO_INCREMENT", "CREATE TABLE"):
        assert leak not in prompt


def test_prompt_stays_small_enough_to_be_cheap(library_schema: SchemaModel) -> None:
    """The largest fixture must not blow up the input budget (~4 chars/token)."""
    prompt = build_user_prompt(library_schema, "Generate realistic data.", 1000)
    assert len(prompt) < 20_000


def test_empty_instructions_get_a_sensible_default(company_schema: SchemaModel) -> None:
    prompt = build_user_prompt(company_schema, "   ", 1000)
    assert "realistic" in prompt.lower()


def test_system_instruction_is_loaded_from_the_prompt_file() -> None:
    instruction = load_system_instruction()
    assert "generation plan" in instruction.lower()
    assert "The schema is authoritative" in instruction


# --------------------------------------------------------------------------- #
# Using Gemini
# --------------------------------------------------------------------------- #


def test_a_gemini_plan_is_used_and_reconciled(company_schema: SchemaModel) -> None:
    good = build_heuristic_plan(company_schema, 1000)
    good.dataset_description = "A software company in Yerevan and Berlin."
    client = _fake_returning(good)

    result = plan_generation(
        company_schema,
        instructions="Employees from Armenia and Germany.",
        base_rows=1000,
        client=client,
        settings=SETTINGS,
    )

    assert not result.used_fallback
    assert result.plan.dataset_description == "A software company in Yerevan and Berlin."
    assert result.model == "fake-gemini"
    assert result.usage is not None and result.usage.total_tokens == 300


def test_the_call_uses_the_planning_temperature(company_schema: SchemaModel) -> None:
    client = _fake_returning(build_heuristic_plan(company_schema, 1000))
    plan_generation(company_schema, client=client, settings=SETTINGS)

    call = client.calls[-1]
    assert call.response_model == "GenerationPlan"
    assert call.temperature == SETTINGS.planning_temperature
    assert call.system_instruction is not None


def test_a_defective_gemini_plan_is_corrected_not_rejected(
    company_schema: SchemaModel,
) -> None:
    """The reconciler is what stands between a bad plan and bad data."""
    bad = build_heuristic_plan(company_schema, 1000)
    bad.table("employees").column("email").nullable_probability = 0.9
    bad.table("employees").column("employee_id").strategy = Strategy.FAKER
    bad.table("employees").row_count = 5_000_000
    bad.tables = [t for t in bad.tables if t.table != "projects"]

    result = plan_generation(
        company_schema, client=_fake_returning(bad), settings=SETTINGS, base_rows=1000
    )

    employees = result.plan.table("employees")
    assert employees.column("email").nullable_probability == 0.0
    assert employees.column("employee_id").strategy is Strategy.SEQUENTIAL
    assert employees.row_count <= 20_000
    assert result.plan.table("projects") is not None
    assert result.reconciliation.correction_count >= 3


def test_the_result_is_always_executable(sample_schema: SchemaModel) -> None:
    """Whatever the model returns, every table and column ends up planned."""
    junk = GenerationPlan(dataset_description="nonsense", tables=[])

    result = plan_generation(
        sample_schema, client=_fake_returning(junk), settings=SETTINGS
    )

    assert result.plan.table_names == sample_schema.table_names
    for table in sample_schema.tables:
        assert result.plan.table(table.name).column_names == table.column_names


# --------------------------------------------------------------------------- #
# Falling back
# --------------------------------------------------------------------------- #


def test_an_unavailable_client_falls_back_to_heuristics(company_schema: SchemaModel) -> None:
    client = FakeLLMClient(is_available=False)

    result = plan_generation(company_schema, client=client, settings=SETTINGS)

    assert result.used_fallback
    assert "not configured" in result.fallback_reason
    assert result.plan.table_names == company_schema.table_names
    assert client.calls == [], "no request should be attempted"


def test_a_failing_client_falls_back_to_heuristics(company_schema: SchemaModel) -> None:
    client = FakeLLMClient(
        responses={"GenerationPlan": build_heuristic_plan(company_schema, 1000)},
        error=LLMError("Gemini is having a bad day."),
    )

    result = plan_generation(company_schema, client=client, settings=SETTINGS)

    assert result.used_fallback
    assert "bad day" in result.fallback_reason
    assert result.plan.table_names == company_schema.table_names


def test_expired_credentials_fall_back_rather_than_crash(company_schema: SchemaModel) -> None:
    """The scenario that would otherwise end a live demo."""
    client = FakeLLMClient(
        responses={"GenerationPlan": GenerationPlan()},
        error=VertexAuthError("Credentials expired."),
    )

    result = plan_generation(company_schema, client=client, settings=SETTINGS)
    assert result.used_fallback
    assert result.plan.tables


def test_fallback_can_be_disabled(company_schema: SchemaModel) -> None:
    client = FakeLLMClient(is_available=False)

    with pytest.raises(VertexAuthError):
        plan_generation(
            company_schema, client=client, settings=SETTINGS, allow_fallback=False
        )


def test_disabled_fallback_propagates_the_underlying_error(
    company_schema: SchemaModel,
) -> None:
    client = FakeLLMClient(
        responses={"GenerationPlan": GenerationPlan()},
        error=LLMError("upstream exploded"),
    )

    with pytest.raises(LLMError, match="upstream exploded"):
        plan_generation(
            company_schema, client=client, settings=SETTINGS, allow_fallback=False
        )


# --------------------------------------------------------------------------- #
# End to end, offline
# --------------------------------------------------------------------------- #


def test_full_offline_pipeline_for_every_fixture(sample_schema: SchemaModel) -> None:
    """Parse -> plan -> reconcile, with no model and no network."""
    result = plan_generation(
        sample_schema,
        instructions="Generate realistic data for a real-world organisation.",
        base_rows=500,
        client=FakeLLMClient(is_available=False),
        settings=SETTINGS,
    )

    assert result.used_fallback
    assert result.reconciliation.corrections == []
    for table in sample_schema.tables:
        table_plan = result.plan.table(table.name)
        assert table_plan.row_count >= 1
        for column in table.columns:
            column_plan = table_plan.column(column.name)
            assert column_plan is not None
            if not column.nullable:
                assert column_plan.nullable_probability == 0.0
            if column.is_primary_key:
                assert column_plan.unique


def test_fake_client_records_what_was_asked(company_schema: SchemaModel) -> None:
    client = _fake_returning(build_heuristic_plan(company_schema, 1000))
    plan_generation(
        company_schema, instructions="Salaries in euros.", client=client, settings=SETTINGS
    )

    assert len(client.prompts_for("GenerationPlan")) == 1
    assert "Salaries in euros." in client.last_prompt


# --------------------------------------------------------------------------- #
# Live Vertex AI — opt in with `pytest -m live`
# --------------------------------------------------------------------------- #


@pytest.mark.live
def test_real_gemini_returns_a_valid_plan(sample_schema: SchemaModel) -> None:
    """Acceptance: a live plan validates and reconciles for every fixture."""
    from app.config import get_settings
    from app.llm.client import build_client

    settings = get_settings()
    if not settings.vertex_configured:
        pytest.skip("GOOGLE_CLOUD_PROJECT is not set")

    result = plan_generation(
        sample_schema,
        instructions=(
            "Generate employees primarily from Armenia and Germany. Salaries should "
            "look realistic for software companies. Most employees should be between "
            "25 and 45."
        ),
        base_rows=1000,
        client=build_client(settings),
        settings=settings,
    )

    assert not result.used_fallback, result.fallback_reason
    assert result.plan.table_names == sample_schema.table_names
    for table in sample_schema.tables:
        assert result.plan.table(table.name).column_names == table.column_names

    # Row counts should vary; a plan that gives every table the same size has not
    # understood the schema.
    counts = {t.row_count for t in result.plan.tables}
    assert len(counts) > 1, "expected the model to scale tables differently"


@pytest.mark.live
def test_real_gemini_reflects_the_user_instructions(company_schema: SchemaModel) -> None:
    from app.config import get_settings
    from app.llm.client import build_client

    settings = get_settings()
    if not settings.vertex_configured:
        pytest.skip("GOOGLE_CLOUD_PROJECT is not set")

    result = plan_generation(
        company_schema,
        instructions=(
            "Generate employees primarily from Armenia and Germany. Salaries should "
            "look realistic for software companies. Most employees should be between "
            "25 and 45."
        ),
        base_rows=1000,
        client=build_client(settings),
        settings=settings,
    )

    employees = result.plan.table("employees")
    salary = employees.column("salary")
    assert salary.semantic_type is SemanticType.SALARY
    assert salary.numeric is not None
    assert salary.numeric.maximum > salary.numeric.minimum > 0

    serialised = result.plan.model_dump_json().lower()
    assert any(token in serialised for token in ("armenia", "hy_am", "yerevan", "germany"))
