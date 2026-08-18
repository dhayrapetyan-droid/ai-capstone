"""The heuristic planner must produce a valid plan for every schema, with no LLM.

This is what makes offline mode, deterministic repair, and the entire offline
test suite possible, so it is held to the same standard as a Gemini plan.
"""

from __future__ import annotations

import pytest

from app.generation.heuristic import build_heuristic_plan, infer_semantic_type
from app.models.plan import RelationRuleKind, SemanticType, Strategy
from app.models.schema import SchemaModel


def test_covers_every_table_and_column(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, base_rows=1000)

    assert plan.table_names == sample_schema.table_names
    for table in sample_schema.tables:
        table_plan = plan.table(table.name)
        assert table_plan is not None
        assert table_plan.column_names == table.column_names


def test_works_for_native_postgres(postgres_native_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(postgres_native_schema, base_rows=500)
    assert plan.table_names == postgres_native_schema.table_names


def test_is_deterministic(company_schema: SchemaModel) -> None:
    first = build_heuristic_plan(company_schema, 1000)
    second = build_heuristic_plan(company_schema, 1000)
    assert first.model_dump() == second.model_dump()


# --------------------------------------------------------------------------- #
# Structural correctness
# --------------------------------------------------------------------------- #


def test_keys_are_never_nullable_and_always_unique(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    for table in sample_schema.tables:
        table_plan = plan.table(table.name)
        for column in table.columns:
            column_plan = table_plan.column(column.name)
            if column.is_primary_key:
                assert column_plan.strategy in (Strategy.SEQUENTIAL, Strategy.FAKER)
                assert column_plan.unique
                assert column_plan.nullable_probability == 0.0


def test_foreign_keys_use_the_foreign_key_strategy(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    for table in sample_schema.tables:
        table_plan = plan.table(table.name)
        for column_name in table.fk_columns:
            column_plan = table_plan.column(column_name)
            assert column_plan.strategy is Strategy.FOREIGN_KEY
            assert column_plan.semantic_type is SemanticType.FOREIGN_KEY


def test_not_null_columns_are_never_given_null_probability(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    for table in sample_schema.tables:
        table_plan = plan.table(table.name)
        for column in table.columns:
            if not column.nullable:
                assert table_plan.column(column.name).nullable_probability == 0.0


def test_enum_columns_get_exactly_the_schema_values(company_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(company_schema, 1000)
    status = plan.table("employees").column("employment_status")
    assert status.strategy is Strategy.CATEGORICAL
    assert status.allowed_values == ["Full-time", "Part-time", "Contract", "Temporary"]


def test_unique_columns_are_marked_unique(library_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(library_schema, 1000)
    assert plan.table("books").column("isbn").unique
    assert plan.table("library_members").column("email").unique


# --------------------------------------------------------------------------- #
# Semantic inference
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("table", "column", "expected"),
    [
        ("employees", "first_name", SemanticType.PERSON_FIRST_NAME),
        ("employees", "last_name", SemanticType.PERSON_LAST_NAME),
        ("employees", "email", SemanticType.EMAIL),
        ("employees", "phone_number", SemanticType.PHONE),
        ("employees", "salary", SemanticType.SALARY),
        ("employees", "job_title", SemanticType.JOB_TITLE),
        ("employees", "hire_date", SemanticType.PAST_DATE),
        ("companies", "city", SemanticType.CITY),
        ("companies", "zip_code", SemanticType.POSTAL_CODE),
        ("companies", "website", SemanticType.URL),
        ("companies", "industry", SemanticType.INDUSTRY),
        ("companies", "name", SemanticType.COMPANY_NAME),
        ("performance_reviews", "rating", SemanticType.RATING),
        ("performance_reviews", "comments", SemanticType.DESCRIPTION),
    ],
)
def test_company_semantic_inference(
    company_schema: SchemaModel, table: str, column: str, expected: SemanticType
) -> None:
    schema_table = company_schema.table(table)
    schema_column = schema_table.column(column)
    assert infer_semantic_type(schema_column, schema_table) is expected


@pytest.mark.parametrize(
    ("table", "column", "expected"),
    [
        ("books", "isbn", SemanticType.ISBN),
        ("books", "title", SemanticType.TITLE),
        ("books", "number_of_pages", SemanticType.PAGE_COUNT),
        ("books", "language", SemanticType.LANGUAGE),
        ("authors", "birth_date", SemanticType.BIRTH_DATE),
        ("authors", "nationality", SemanticType.COUNTRY),
        ("authors", "biography", SemanticType.DESCRIPTION),
        ("library_members", "date_of_birth", SemanticType.BIRTH_DATE),
        ("publishers", "contact_email", SemanticType.EMAIL),
        ("publishers", "name", SemanticType.COMPANY_NAME),
    ],
)
def test_library_semantic_inference(
    library_schema: SchemaModel, table: str, column: str, expected: SemanticType
) -> None:
    schema_table = library_schema.table(table)
    schema_column = schema_table.column(column)
    assert infer_semantic_type(schema_column, schema_table) is expected


def test_death_date_is_a_past_date_not_a_future_one(library_schema: SchemaModel) -> None:
    """A dataset where authors die in 2027 reads as obviously fake."""
    authors = library_schema.table("authors")
    assert infer_semantic_type(authors.column("death_date"), authors) is SemanticType.PAST_DATE


def test_sparse_columns_are_mostly_null(library_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(library_schema, 1000)
    death_date = plan.table("authors").column("death_date")
    assert death_date.nullable_probability >= 0.8, "most authors should still be alive"


def test_a_name_rule_never_contradicts_the_storage_type(
    restaurant_schema: SchemaModel,
) -> None:
    """`opening_hours` is a VARCHAR, so it must not be planned as a date."""
    plan = build_heuristic_plan(restaurant_schema, 1000)
    opening_hours = plan.table("restaurants").column("opening_hours")
    assert opening_hours.strategy is not Strategy.DATE_RANGE


# --------------------------------------------------------------------------- #
# Numeric bounds
# --------------------------------------------------------------------------- #


def test_rating_is_capped_at_five_not_at_the_type_limit(
    restaurant_schema: SchemaModel,
) -> None:
    """NUMERIC(3,2) permits 9.99; a five-star rating scale does not."""
    plan = build_heuristic_plan(restaurant_schema, 1000)
    rating = plan.table("restaurants").column("rating")
    assert rating.numeric is not None
    assert rating.numeric.minimum == 1.0
    assert rating.numeric.maximum == 5.0


def test_check_constrained_rating_uses_the_check_bounds(
    company_schema: SchemaModel,
) -> None:
    plan = build_heuristic_plan(company_schema, 1000)
    rating = plan.table("performance_reviews").column("rating")
    assert (rating.numeric.minimum, rating.numeric.maximum) == (1.0, 5.0)
    assert rating.numeric.decimals == 0, "an INTEGER rating has no decimal places"


def test_numeric_decimals_follow_the_column_scale(company_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(company_schema, 1000)
    salary = plan.table("employees").column("salary")
    assert salary.numeric.decimals == 2  # DECIMAL(10,2)


def test_numeric_bounds_fit_inside_the_type(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    for table in sample_schema.tables:
        table_plan = plan.table(table.name)
        for column in table.columns:
            column_plan = table_plan.column(column.name)
            if column_plan.numeric is None:
                continue
            bounds = column.type.value_bounds()
            assert bounds is not None
            assert column_plan.numeric.minimum >= float(bounds[0])
            assert column_plan.numeric.maximum <= float(bounds[1])


# --------------------------------------------------------------------------- #
# Relation rules
# --------------------------------------------------------------------------- #


def test_available_quantity_rule_is_inferred(library_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(library_schema, 1000)
    rules = plan.table("book_inventory").relation_rules
    assert any(
        rule.kind is RelationRuleKind.LESS_OR_EQUAL
        and rule.columns == ["available_quantity", "quantity"]
        for rule in rules
    )


def test_two_foreign_keys_to_one_parent_produce_a_not_equal_rule(
    company_schema: SchemaModel,
) -> None:
    """Nobody reviews themselves."""
    plan = build_heuristic_plan(company_schema, 1000)
    rules = plan.table("performance_reviews").relation_rules
    assert any(
        rule.kind is RelationRuleKind.NOT_EQUAL
        and rule.columns == ["employee_id", "reviewer_id"]
        for rule in rules
    )


def test_date_ordering_rules_are_inferred(company_schema, library_schema) -> None:
    projects = build_heuristic_plan(company_schema, 1000).table("projects")
    assert any(
        rule.kind is RelationRuleKind.ORDER and rule.columns == ["start_date", "end_date"]
        for rule in projects.relation_rules
    )

    authors = build_heuristic_plan(library_schema, 1000).table("authors")
    assert any(
        rule.kind is RelationRuleKind.ORDER and rule.columns == ["birth_date", "death_date"]
        for rule in authors.relation_rules
    )


def test_relation_rules_only_name_real_columns(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    for table in sample_schema.tables:
        for rule in plan.table(table.name).relation_rules:
            for column in rule.columns:
                assert table.column(column) is not None


# --------------------------------------------------------------------------- #
# Row counts
# --------------------------------------------------------------------------- #


def test_lookup_tables_are_smaller_than_fact_tables(company_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(company_schema, 1000)
    companies = plan.table("companies").row_count
    employees = plan.table("employees").row_count
    assert companies < employees, "a thousand companies employing a thousand people is absurd"


def test_junction_tables_are_larger_than_their_parents(company_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(company_schema, 1000)
    assert plan.table("employee_projects").row_count > plan.table("projects").row_count


def test_row_counts_scale_with_the_base(company_schema: SchemaModel) -> None:
    small = build_heuristic_plan(company_schema, 100)
    large = build_heuristic_plan(company_schema, 1000)
    assert large.total_rows > small.total_rows


def test_every_row_count_is_positive(sample_schema: SchemaModel) -> None:
    plan = build_heuristic_plan(sample_schema, 1000)
    assert all(t.row_count >= 1 for t in plan.tables)
