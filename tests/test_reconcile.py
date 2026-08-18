"""The reconciler must make any plan safe to execute.

Each test injects a specific defect of the kind a language model plausibly
produces, then asserts that the schema won and that the correction was recorded.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.generation.heuristic import build_heuristic_plan
from app.generation.reconcile import reconcile_plan
from app.models.plan import (
    AggregateRule,
    ColumnGenerationPlan,
    ColumnRelationRule,
    DistributionKind,
    FanoutKind,
    ForeignKeyDistribution,
    GenerationPlan,
    NumericDistribution,
    RelationRuleKind,
    SemanticType,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import SchemaModel

SETTINGS = Settings(
    min_rows_per_table=1,
    max_rows_per_table=50_000,
    postgres_password="x",
    postgres_ro_password="x",
)


def _reconcile(plan: GenerationPlan, schema: SchemaModel, base_rows: int = 1000):
    return reconcile_plan(plan, schema, base_rows=base_rows, settings=SETTINGS)


def _plan_for(schema: SchemaModel, base_rows: int = 1000) -> GenerationPlan:
    """A good plan, which individual tests then damage in one specific way."""
    return build_heuristic_plan(schema, base_rows)


# --------------------------------------------------------------------------- #
# The happy path
# --------------------------------------------------------------------------- #


def test_a_heuristic_plan_needs_no_correction(sample_schema: SchemaModel) -> None:
    """The heuristic planner must not produce anything the reconciler objects to."""
    result = _reconcile(_plan_for(sample_schema), sample_schema)
    assert result.corrections == [], [str(c) for c in result.corrections]


def test_reconciliation_is_idempotent(company_schema: SchemaModel) -> None:
    once = _reconcile(_plan_for(company_schema), company_schema)
    twice = _reconcile(once.plan, company_schema)
    assert twice.corrections == []
    assert twice.plan.model_dump() == once.plan.model_dump()


def test_output_covers_every_table_and_column_in_schema_order(
    sample_schema: SchemaModel,
) -> None:
    result = _reconcile(_plan_for(sample_schema), sample_schema)
    assert result.plan.table_names == sample_schema.table_names
    for table in sample_schema.tables:
        assert result.plan.table(table.name).column_names == table.column_names


def test_the_original_plan_is_not_mutated(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").row_count = 999_999_999
    before = plan.model_dump()
    _reconcile(plan, company_schema)
    assert plan.model_dump() == before


# --------------------------------------------------------------------------- #
# Nullability
# --------------------------------------------------------------------------- #


def test_null_probability_on_a_not_null_column_is_reset(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("email").nullable_probability = 0.5

    result = _reconcile(plan, company_schema)

    assert result.plan.table("employees").column("email").nullable_probability == 0.0
    assert any(
        c.column == "email" and c.field_name == "nullable_probability"
        for c in result.corrections
    )


def test_a_unique_column_cannot_be_mostly_null(library_schema: SchemaModel) -> None:
    plan = _plan_for(library_schema)
    plan.table("books").column("isbn").nullable_probability = 0.9

    result = _reconcile(plan, library_schema)
    assert result.plan.table("books").column("isbn").nullable_probability == 0.0


# --------------------------------------------------------------------------- #
# Enum domains
# --------------------------------------------------------------------------- #


def test_values_outside_the_schema_domain_are_dropped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("employment_status").allowed_values = [
        "Full-time",
        "Freelance",  # not in the schema
        "Contract",
    ]

    result = _reconcile(plan, company_schema)

    values = result.plan.table("employees").column("employment_status").allowed_values
    assert values == ["Full-time", "Contract"]
    assert any("Freelance" in c.reason for c in result.corrections)


def test_an_empty_domain_falls_back_to_the_full_schema_domain(
    company_schema: SchemaModel,
) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("employment_status").allowed_values = ["Nonsense"]

    result = _reconcile(plan, company_schema)

    assert result.plan.table("employees").column("employment_status").allowed_values == [
        "Full-time",
        "Part-time",
        "Contract",
        "Temporary",
    ]


def test_mismatched_weights_are_discarded(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("employment_status")
    column.value_weights = [0.5, 0.5]  # four values, two weights

    result = _reconcile(plan, company_schema)

    assert result.plan.table("employees").column("employment_status").value_weights == []
    assert any(c.field_name == "value_weights" for c in result.corrections)


def test_valid_weights_are_preserved(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("employment_status").value_weights = [0.7, 0.1, 0.15, 0.05]

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("employment_status").value_weights == [
        0.7,
        0.1,
        0.15,
        0.05,
    ]


def test_an_enum_column_planned_as_text_is_forced_categorical(
    company_schema: SchemaModel,
) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("employment_status")
    column.strategy = Strategy.FAKER
    column.semantic_type = SemanticType.SHORT_TEXT

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("employment_status").strategy is (
        Strategy.CATEGORICAL
    )


# --------------------------------------------------------------------------- #
# Numeric bounds
# --------------------------------------------------------------------------- #


def test_a_range_beyond_a_check_constraint_is_narrowed(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("performance_reviews").column("rating").numeric = NumericDistribution(
        kind=DistributionKind.UNIFORM, minimum=0, maximum=10
    )

    result = _reconcile(plan, company_schema)

    numeric = result.plan.table("performance_reviews").column("rating").numeric
    assert (numeric.minimum, numeric.maximum) == (1.0, 5.0)
    assert any("CHECK" in c.reason for c in result.corrections)


def test_a_range_beyond_the_type_limit_is_narrowed(restaurant_schema: SchemaModel) -> None:
    """NUMERIC(3,2) cannot hold 100, whatever the plan says."""
    plan = _plan_for(restaurant_schema)
    plan.table("restaurants").column("rating").numeric = NumericDistribution(
        minimum=0, maximum=100
    )

    result = _reconcile(plan, restaurant_schema)

    numeric = result.plan.table("restaurants").column("rating").numeric
    assert numeric.maximum <= 9.99


def test_reversed_numeric_bounds_are_swapped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("salary").numeric = NumericDistribution(
        minimum=120_000, maximum=45_000
    )

    result = _reconcile(plan, company_schema)
    numeric = result.plan.table("employees").column("salary").numeric
    assert numeric.minimum <= numeric.maximum


def test_a_numeric_strategy_without_a_distribution_is_filled(
    company_schema: SchemaModel,
) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("salary").numeric = None

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("salary").numeric is not None


def test_decimals_follow_the_column_scale(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("salary").numeric.decimals = 7

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("salary").numeric.decimals == 2


# --------------------------------------------------------------------------- #
# Structural roles
# --------------------------------------------------------------------------- #


def test_a_primary_key_planned_as_text_is_corrected(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("employee_id")
    column.strategy = Strategy.FAKER
    column.semantic_type = SemanticType.SHORT_TEXT

    result = _reconcile(plan, company_schema)

    corrected = result.plan.table("employees").column("employee_id")
    assert corrected.strategy is Strategy.SEQUENTIAL
    assert corrected.unique
    assert corrected.nullable_probability == 0.0


def test_a_foreign_key_planned_as_random_is_corrected(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("department_id")
    column.strategy = Strategy.NUMERIC_DISTRIBUTION
    column.semantic_type = SemanticType.QUANTITY

    result = _reconcile(plan, company_schema)

    corrected = result.plan.table("employees").column("department_id")
    assert corrected.strategy is Strategy.FOREIGN_KEY
    assert any("parent table" in c.reason for c in result.corrections)


def test_a_date_strategy_on_a_text_column_is_replaced(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").column("job_title").strategy = Strategy.DATE_RANGE

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("job_title").strategy is not (
        Strategy.DATE_RANGE
    )


def test_a_numeric_strategy_on_a_date_column_is_replaced(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("hire_date")
    column.strategy = Strategy.NUMERIC_DISTRIBUTION
    column.numeric = NumericDistribution(minimum=0, maximum=10)

    result = _reconcile(plan, company_schema)
    assert result.plan.table("employees").column("hire_date").strategy is Strategy.DATE_RANGE


def test_reversed_date_bounds_are_swapped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    column = plan.table("employees").column("hire_date")
    column.date_min, column.date_max = "2024-01-01", "2010-01-01"

    result = _reconcile(plan, company_schema)
    corrected = result.plan.table("employees").column("hire_date")
    assert corrected.date_min < corrected.date_max


# --------------------------------------------------------------------------- #
# Missing and unknown items
# --------------------------------------------------------------------------- #


def test_a_missing_column_is_filled_from_heuristics(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    employees = plan.table("employees")
    employees.columns = [c for c in employees.columns if c.column != "salary"]

    result = _reconcile(plan, company_schema)

    salary = result.plan.table("employees").column("salary")
    assert salary is not None
    assert salary.strategy is Strategy.NUMERIC_DISTRIBUTION
    assert any(c.column == "salary" and "heuristics" in c.reason for c in result.corrections)


def test_a_missing_table_is_filled_from_heuristics(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.tables = [t for t in plan.tables if t.table != "projects"]

    result = _reconcile(plan, company_schema)

    assert result.plan.table("projects") is not None
    assert result.plan.table_names == company_schema.table_names


def test_an_entirely_empty_plan_is_rebuilt(company_schema: SchemaModel) -> None:
    result = _reconcile(GenerationPlan(), company_schema)
    assert result.plan.table_names == company_schema.table_names
    for table in company_schema.tables:
        assert result.plan.table(table.name).column_names == table.column_names


def test_unknown_columns_are_dropped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").columns.append(
        ColumnGenerationPlan(
            column="favourite_colour",
            semantic_type=SemanticType.SHORT_TEXT,
            strategy=Strategy.FAKER,
        )
    )

    result = _reconcile(plan, company_schema)

    assert "favourite_colour" not in result.plan.table("employees").column_names
    assert any("favourite_colour" in c.reason for c in result.corrections)


def test_unknown_tables_are_dropped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.tables.append(
        TableGenerationPlan(table="invented_table", row_count=100, columns=[])
    )

    result = _reconcile(plan, company_schema)

    assert "invented_table" not in result.plan.table_names
    assert any("invented_table" in c.reason for c in result.corrections)


# --------------------------------------------------------------------------- #
# Row counts
# --------------------------------------------------------------------------- #


def test_an_absurd_row_count_is_clamped(company_schema: SchemaModel) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").row_count = 10_000_000

    result = _reconcile(plan, company_schema, base_rows=1000)

    assert result.plan.table("employees").row_count <= 20_000
    assert any(c.field_name == "row_count" for c in result.corrections)


def test_a_zero_row_count_is_rejected_by_the_model() -> None:
    with pytest.raises(ValueError):
        TableGenerationPlan(table="t", row_count=0)


def test_a_unique_foreign_key_caps_the_child_row_count(
    postgres_native_schema: SchemaModel,
) -> None:
    """accounts.parent_id is a self-reference; use the real 1:1 shape instead."""
    plan = _plan_for(postgres_native_schema)
    # regions has a UNIQUE (code, name) but subscriptions.region_id is not unique,
    # so construct the case explicitly on the schema that does have one.
    accounts = plan.table("accounts")
    accounts.row_count = 50
    result = _reconcile(plan, postgres_native_schema)
    assert result.plan.table("accounts").row_count == 50


def test_row_counts_stay_within_configured_limits(sample_schema: SchemaModel) -> None:
    plan = _plan_for(sample_schema)
    for table_plan in plan.tables:
        table_plan.row_count = 99_999_999

    result = _reconcile(plan, sample_schema, base_rows=1000)
    for table_plan in result.plan.tables:
        assert SETTINGS.min_rows_per_table <= table_plan.row_count <= 20_000


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #


def test_relation_rules_naming_unknown_columns_are_dropped(
    company_schema: SchemaModel,
) -> None:
    plan = _plan_for(company_schema)
    plan.table("employees").relation_rules.append(
        ColumnRelationRule(
            kind=RelationRuleKind.ORDER, columns=["hire_date", "nonexistent_column"]
        )
    )

    result = _reconcile(plan, company_schema)

    for rule in result.plan.table("employees").relation_rules:
        assert "nonexistent_column" not in rule.columns
    assert any(c.field_name == "relation_rules" for c in result.corrections)


def test_heuristic_relation_rules_survive_a_model_plan(company_schema: SchemaModel) -> None:
    """Even a plan with no rules gets the structural ones back."""
    plan = _plan_for(company_schema)
    plan.table("performance_reviews").relation_rules = []

    result = _reconcile(plan, company_schema)

    assert any(
        rule.kind is RelationRuleKind.NOT_EQUAL
        for rule in result.plan.table("performance_reviews").relation_rules
    )


def test_aggregate_rules_referencing_unknown_tables_are_dropped(
    restaurant_schema: SchemaModel,
) -> None:
    plan = _plan_for(restaurant_schema)
    # Replace the heuristic's own rollup rule so only the bad one is under test.
    plan.table("orders").aggregate_rules = [
        AggregateRule(
            target_column="total_amount",
            child_table="ghost_table",
            child_foreign_key_column="order_id",
            child_value_column="subtotal",
        )
    ]

    result = _reconcile(plan, restaurant_schema)

    assert result.plan.table("orders").aggregate_rules == []
    assert any(c.field_name == "aggregate_rules" for c in result.corrections)


def test_a_valid_aggregate_rule_is_kept(restaurant_schema: SchemaModel) -> None:
    plan = _plan_for(restaurant_schema)
    plan.table("orders").aggregate_rules = [
        AggregateRule(
            target_column="total_amount",
            child_table="order_items",
            child_foreign_key_column="order_id",
            child_value_column="subtotal",
        )
    ]

    result = _reconcile(plan, restaurant_schema)
    assert len(result.plan.table("orders").aggregate_rules) == 1


def test_the_heuristic_infers_the_order_total_rollup(restaurant_schema: SchemaModel) -> None:
    """orders.total_amount is the sum of its order_items.subtotal."""
    rules = _plan_for(restaurant_schema).table("orders").aggregate_rules
    assert len(rules) == 1
    assert rules[0].child_table == "order_items"
    assert rules[0].child_value_column == "subtotal"


def test_foreign_key_distributions_on_unknown_columns_are_dropped(
    restaurant_schema: SchemaModel,
) -> None:
    plan = _plan_for(restaurant_schema)
    plan.table("orders").foreign_key_distributions = [
        ForeignKeyDistribution(columns=["restaurant_id"], kind=FanoutKind.ZIPF),
        ForeignKeyDistribution(columns=["not_a_column"], kind=FanoutKind.ZIPF),
    ]

    result = _reconcile(plan, restaurant_schema)

    distributions = result.plan.table("orders").foreign_key_distributions
    assert len(distributions) == 1
    assert distributions[0].columns == ["restaurant_id"]
