"""Plan-model validation, and the constraints Gemini's response schema imposes.

The second group matters as much as the first: if these models cannot be
converted to a Gemini response schema, structured output fails at runtime with a
confusing API error rather than here.
"""

from __future__ import annotations

import json
from datetime import date

import pytest
from pydantic import ValidationError

from app.models.plan import (
    ColumnGenerationPlan,
    ColumnRelationRule,
    GenerationPlan,
    NumericDistribution,
    RelationRuleKind,
    SemanticType,
    Strategy,
    TableGenerationPlan,
)


def _column(**kwargs) -> ColumnGenerationPlan:
    return ColumnGenerationPlan(
        column=kwargs.pop("column", "c"),
        semantic_type=kwargs.pop("semantic_type", SemanticType.SHORT_TEXT),
        strategy=kwargs.pop("strategy", Strategy.FAKER),
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Field validation
# --------------------------------------------------------------------------- #


def test_nullable_probability_is_a_probability() -> None:
    _column(nullable_probability=0.0)
    _column(nullable_probability=1.0)
    with pytest.raises(ValidationError):
        _column(nullable_probability=1.5)
    with pytest.raises(ValidationError):
        _column(nullable_probability=-0.1)


def test_pool_size_is_bounded() -> None:
    _column(pool_size=20)
    _column(pool_size=400)
    with pytest.raises(ValidationError):
        _column(pool_size=5)
    with pytest.raises(ValidationError):
        _column(pool_size=10_000)


def test_iso_dates_are_validated_at_the_boundary() -> None:
    plan = _column(date_min="1985-03-14", date_max="2005-12-31")
    assert plan.parsed_date_min == date(1985, 3, 14)
    assert plan.parsed_date_max == date(2005, 12, 31)

    with pytest.raises(ValidationError, match="ISO-8601"):
        _column(date_min="14/03/1985")
    with pytest.raises(ValidationError):
        _column(date_max="not a date")


def test_empty_date_strings_become_none() -> None:
    plan = _column(date_min="", date_max=None)
    assert plan.date_min is None
    assert plan.parsed_date_min is None


def test_outlier_fraction_is_capped() -> None:
    NumericDistribution(outlier_fraction=0.1)
    with pytest.raises(ValidationError):
        NumericDistribution(outlier_fraction=0.5)


def test_relation_rules_need_at_least_one_column() -> None:
    ColumnRelationRule(kind=RelationRuleKind.NOT_EQUAL, columns=["a", "b"])
    with pytest.raises(ValidationError):
        ColumnRelationRule(kind=RelationRuleKind.NOT_EQUAL, columns=[])


def test_row_count_must_be_positive() -> None:
    TableGenerationPlan(table="t", row_count=1)
    with pytest.raises(ValidationError):
        TableGenerationPlan(table="t", row_count=0)


def test_prose_fields_are_length_capped() -> None:
    """Long descriptions waste output tokens and risk truncating the response."""
    with pytest.raises(ValidationError):
        _column(description="x" * 500)
    with pytest.raises(ValidationError):
        GenerationPlan(dataset_description="x" * 1000)


# --------------------------------------------------------------------------- #
# Lookups
# --------------------------------------------------------------------------- #


def test_lookups_are_case_insensitive() -> None:
    plan = GenerationPlan(
        tables=[
            TableGenerationPlan(
                table="employees", row_count=10, columns=[_column(column="salary")]
            )
        ]
    )
    assert plan.table("EMPLOYEES") is not None
    assert plan.table("employees").column("SALARY") is not None
    assert plan.table("missing") is None


def test_total_rows_sums_the_tables() -> None:
    plan = GenerationPlan(
        tables=[
            TableGenerationPlan(table="a", row_count=10),
            TableGenerationPlan(table="b", row_count=32),
        ]
    )
    assert plan.total_rows == 42


def test_pool_keys_are_collected_without_duplicates() -> None:
    plan = GenerationPlan(
        tables=[
            TableGenerationPlan(
                table="a",
                row_count=1,
                columns=[
                    _column(column="x", strategy=Strategy.LLM_POOL, pool_key="titles"),
                    _column(column="y", strategy=Strategy.LLM_POOL, pool_key="titles"),
                    _column(column="z", strategy=Strategy.LLM_POOL, pool_key="names"),
                    _column(column="w", strategy=Strategy.FAKER, pool_key="ignored"),
                ],
            )
        ]
    )
    assert plan.pool_keys() == ["titles", "names"]


# --------------------------------------------------------------------------- #
# Gemini response-schema compatibility
# --------------------------------------------------------------------------- #


def test_the_plan_converts_to_a_gemini_response_schema() -> None:
    """If this breaks, structured output fails at runtime with an opaque error."""
    from google.genai import _transformers

    schema = _transformers.t_schema(None, GenerationPlan)
    payload = json.dumps(schema.model_dump(exclude_none=True, mode="json"))

    assert payload
    # Gemini cannot follow references or open-ended unions.
    assert "$ref" not in payload
    assert "$defs" not in payload
    assert "anyOf" not in payload


def test_the_schema_uses_no_free_form_objects() -> None:
    """Gemini has no reliable support for dict-typed fields."""
    schema = GenerationPlan.model_json_schema()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" not in node:
                raise AssertionError(f"free-form object in the schema: {node}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)


def test_enums_serialise_as_plain_strings() -> None:
    payload = json.loads(
        GenerationPlan(
            tables=[
                TableGenerationPlan(
                    table="t",
                    row_count=1,
                    columns=[_column(strategy=Strategy.CATEGORICAL)],
                )
            ]
        ).model_dump_json()
    )
    assert payload["tables"][0]["columns"][0]["strategy"] == "CATEGORICAL"


def test_a_plan_round_trips_through_json() -> None:
    original = GenerationPlan(
        dataset_description="round trip",
        domain="test",
        tables=[
            TableGenerationPlan(
                table="t",
                row_count=25,
                columns=[
                    _column(
                        column="salary",
                        semantic_type=SemanticType.SALARY,
                        strategy=Strategy.NUMERIC_DISTRIBUTION,
                        numeric=NumericDistribution(minimum=1.0, maximum=2.0, decimals=2),
                    )
                ],
                relation_rules=[
                    ColumnRelationRule(
                        kind=RelationRuleKind.ORDER, columns=["start_date", "end_date"]
                    )
                ],
            )
        ],
    )
    restored = GenerationPlan.model_validate_json(original.model_dump_json())
    assert restored == original
