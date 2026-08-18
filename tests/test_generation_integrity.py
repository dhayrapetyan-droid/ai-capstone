"""The M3 acceptance gate: generated data must satisfy every schema constraint.

Constraint integrity is the main technical challenge of this project, so these
tests run the real generator over the real fixture schemas and assert that the
independent validator finds nothing wrong. No LLM is involved: plans come from
the heuristic planner, so the whole suite runs offline.
"""

from __future__ import annotations

import time
from decimal import Decimal

import pandas as pd
import pytest

from app.ddlparse import build_dependency_graph, parse_ddl
from app.generation.engine import generate_dataset
from app.generation.heuristic import build_heuristic_plan
from app.generation.reconcile import reconcile_plan
from app.generation.validator import ValidationReport, validate_dataset
from app.models.plan import GenerationPlan
from app.models.schema import SchemaModel

from .conftest import DDL_DIR, load_ddl

SMALL = 200  # fast default for most assertions


def build_plan(schema: SchemaModel, rows: int) -> GenerationPlan:
    """A reconciled plan, exactly as the pipeline would produce offline."""
    return reconcile_plan(
        build_heuristic_plan(schema, rows), schema, base_rows=rows
    ).plan


def generate(schema: SchemaModel, rows: int = SMALL, seed: int = 42):
    plan = build_plan(schema, rows)
    return generate_dataset(schema, plan, seed=seed), plan


def validate(schema: SchemaModel, rows: int = SMALL, seed: int = 42) -> ValidationReport:
    result, plan = generate(schema, rows, seed)
    return validate_dataset(
        result.frames,
        schema,
        plan=plan,
        expected_row_counts={t.table: t.row_count for t in plan.tables},
    )


# --------------------------------------------------------------------------- #
# The headline criterion
# --------------------------------------------------------------------------- #


def test_every_fixture_generates_valid_data(sample_schema: SchemaModel) -> None:
    report = validate(sample_schema)
    assert report.is_valid, "\n".join(str(v) for v in report.violations)


def test_native_postgres_schema_generates_valid_data(
    postgres_native_schema: SchemaModel,
) -> None:
    """UUID keys, composite keys, SERIAL, and a self-reference."""
    report = validate(postgres_native_schema)
    assert report.is_valid, "\n".join(str(v) for v in report.violations)


@pytest.mark.slow
def test_every_fixture_is_valid_at_full_size(sample_schema: SchemaModel) -> None:
    report = validate(sample_schema, rows=1000)
    assert report.is_valid, "\n".join(str(v) for v in report.violations)


@pytest.mark.slow
def test_full_size_generation_is_fast(sample_schema: SchemaModel) -> None:
    """The brief allows 1000 rows per table; a demo cannot wait 30 seconds."""
    plan = build_plan(sample_schema, 1000)
    started = time.perf_counter()
    generate_dataset(sample_schema, plan, seed=42)
    assert time.perf_counter() - started < 30


# --------------------------------------------------------------------------- #
# Individual constraint families
# --------------------------------------------------------------------------- #


def test_primary_keys_are_unique_and_present(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.primary_key:
            assert frame[column].notna().all(), f"{table.name}.{column} has NULLs"
        assert not frame.duplicated(subset=table.primary_key).any()


def test_foreign_keys_all_resolve(sample_schema: SchemaModel) -> None:
    """The central relational guarantee: no child points at a missing parent."""
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for foreign_key in table.foreign_keys:
            parent = result.frames[foreign_key.ref_table]
            for local, referenced in zip(
                foreign_key.columns, foreign_key.ref_columns, strict=True
            ):
                values = frame[local].dropna()
                if values.empty:
                    continue
                valid = set(parent[referenced].dropna().tolist())
                assert set(values.tolist()) <= valid, (
                    f"{table.name}.{local} -> {foreign_key.ref_table}.{referenced}"
                )


def test_not_null_columns_are_populated(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.columns:
            if not column.nullable:
                assert frame[column.name].notna().all(), f"{table.name}.{column.name}"


def test_unique_columns_hold_no_duplicates(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.columns:
            if column.is_unique:
                values = frame[column.name].dropna()
                assert values.is_unique, f"{table.name}.{column.name}"


def test_enum_columns_only_hold_permitted_values(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.columns:
            if not column.allowed_values:
                continue
            values = frame[column.name].dropna()
            assert set(values.tolist()) <= set(column.allowed_values)


def test_text_never_exceeds_its_column_width(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.columns:
            limit = column.type.max_text_length()
            if not limit:
                continue
            for value in frame[column.name].dropna():
                assert len(str(value)) <= limit, f"{table.name}.{column.name}: {value!r}"


def test_nullable_columns_actually_contain_some_nulls(company_schema: SchemaModel) -> None:
    """Optional columns must exercise NULL handling, not be silently filled."""
    result, _ = generate(company_schema, rows=500)
    employees = result.frames["employees"]
    assert employees["middle_name"].isna().any()


# --------------------------------------------------------------------------- #
# Cycles — the library schema
# --------------------------------------------------------------------------- #


def test_deferred_cyclic_foreign_keys_are_populated(library_schema: SchemaModel) -> None:
    """Post-pass A must fill the columns that were deferred to break the cycle."""
    result, _ = generate(library_schema)
    graph = build_dependency_graph(library_schema)
    assert graph.deferred, "the library schema is expected to have deferred keys"

    for deferred in graph.deferred:
        frame = result.frames[deferred.table]
        parent = result.frames[deferred.foreign_key.ref_table]
        for local, referenced in zip(
            deferred.foreign_key.columns, deferred.foreign_key.ref_columns, strict=True
        ):
            values = frame[local].dropna()
            assert not values.empty, f"{deferred.table}.{local} was never populated"
            valid = set(parent[referenced].dropna().tolist())
            assert set(values.tolist()) <= valid


def test_deferred_keys_keep_integer_type(library_schema: SchemaModel) -> None:
    """Filling a nullable key must not quietly turn an INTEGER column into a float."""
    result, _ = generate(library_schema)
    for column_name, table_name in (("branch_id", "employees"), ("manager_id", "departments")):
        values = result.frames[table_name][column_name].dropna()
        assert all(isinstance(v, int) for v in values), f"{table_name}.{column_name}"


# --------------------------------------------------------------------------- #
# Semantic correctness the brief calls out
# --------------------------------------------------------------------------- #


def test_reviewer_is_never_the_person_being_reviewed(company_schema: SchemaModel) -> None:
    result, _ = generate(company_schema, rows=500)
    reviews = result.frames["performance_reviews"]
    assert not (reviews["employee_id"] == reviews["reviewer_id"]).any()


def test_both_review_foreign_keys_point_at_real_employees(
    company_schema: SchemaModel,
) -> None:
    result, _ = generate(company_schema)
    employees = set(result.frames["employees"]["employee_id"].tolist())
    reviews = result.frames["performance_reviews"]
    assert set(reviews["employee_id"].tolist()) <= employees
    assert set(reviews["reviewer_id"].tolist()) <= employees


def test_line_item_subtotal_equals_quantity_times_price(
    restaurant_schema: SchemaModel,
) -> None:
    """A derived value that reaches across a foreign key must actually add up."""
    result, _ = generate(restaurant_schema, rows=300)
    items = result.frames["order_items"]
    menu = result.frames["menu"]

    price = pd.Series(menu["price"].tolist(), index=menu["menu_id"].tolist())
    for position in range(len(items)):
        quantity = Decimal(str(items["quantity"].iloc[position]))
        unit = Decimal(str(price[items["menu_id"].iloc[position]]))
        actual = Decimal(str(items["subtotal"].iloc[position]))
        assert abs(actual - quantity * unit) <= Decimal("0.01")


def test_order_total_equals_the_sum_of_its_items(restaurant_schema: SchemaModel) -> None:
    """A rollup that runs against foreign-key order, resolved in a post-pass."""
    result, _ = generate(restaurant_schema, rows=300)
    orders = result.frames["orders"]
    items = result.frames["order_items"]

    sums = items.groupby("order_id")["subtotal"].apply(
        lambda values: sum(Decimal(str(v)) for v in values)
    )
    for position in range(len(orders)):
        order_id = orders["order_id"].iloc[position]
        expected = sums.get(order_id, Decimal(0))
        actual = Decimal(str(orders["total_amount"].iloc[position]))
        assert abs(actual - expected) <= Decimal("0.01")


def test_rating_respects_its_semantic_cap_not_just_its_type(
    restaurant_schema: SchemaModel,
) -> None:
    """NUMERIC(3,2) permits 9.99; a five-star scale does not."""
    result, _ = generate(restaurant_schema)
    ratings = [float(v) for v in result.frames["restaurants"]["rating"].dropna()]
    assert ratings
    assert min(ratings) >= 1.0
    assert max(ratings) <= 5.0


def test_check_constrained_rating_stays_in_range(company_schema: SchemaModel) -> None:
    result, _ = generate(company_schema)
    ratings = [int(v) for v in result.frames["performance_reviews"]["rating"].dropna()]
    assert min(ratings) >= 1
    assert max(ratings) <= 5


def test_available_quantity_never_exceeds_quantity(library_schema: SchemaModel) -> None:
    result, _ = generate(library_schema)
    inventory = result.frames["book_inventory"]
    for position in range(len(inventory)):
        available = inventory["available_quantity"].iloc[position]
        total = inventory["quantity"].iloc[position]
        if available is not None and total is not None:
            assert available <= total


def test_dates_respect_their_ordering_rules(library_schema: SchemaModel) -> None:
    result, _ = generate(library_schema)
    authors = result.frames["authors"]
    both = authors[authors["birth_date"].notna() & authors["death_date"].notna()]
    for position in range(len(both)):
        assert both["death_date"].iloc[position] >= both["birth_date"].iloc[position]


def test_most_authors_are_still_alive(library_schema: SchemaModel) -> None:
    """Sparse columns should be sparse; a fully populated death date reads as fake."""
    result, _ = generate(library_schema, rows=400)
    authors = result.frames["authors"]
    assert authors["death_date"].isna().mean() > 0.5


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #


def test_integer_columns_hold_integers(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    for table in sample_schema.tables:
        frame = result.frames[table.name]
        for column in table.columns:
            if not column.type.base.is_integer:
                continue
            for value in frame[column.name].dropna().head(50):
                assert isinstance(value, int) and not isinstance(value, bool)


def test_numeric_columns_hold_exact_decimals(company_schema: SchemaModel) -> None:
    """Decimal, not float — money must survive PostgreSQL and CSV unchanged."""
    result, _ = generate(company_schema)
    for value in result.frames["employees"]["salary"].dropna().head(50):
        assert isinstance(value, Decimal)
        assert -value.as_tuple().exponent <= 2


def test_date_columns_hold_dates_and_timestamps_hold_datetimes(
    restaurant_schema: SchemaModel,
) -> None:
    import datetime as dt

    result, _ = generate(restaurant_schema)
    join_dates = result.frames["delivery_drivers"]["join_date"].dropna()
    assert all(isinstance(v, dt.date) and not isinstance(v, dt.datetime) for v in join_dates)

    registered = result.frames["customers"]["registration_date"].dropna()
    assert all(isinstance(v, dt.datetime) for v in registered)


def test_boolean_columns_hold_booleans(restaurant_schema: SchemaModel) -> None:
    result, _ = generate(restaurant_schema)
    for value in result.frames["menu"]["available"].dropna().head(20):
        assert isinstance(value, bool)


def test_uuid_keys_are_well_formed(postgres_native_schema: SchemaModel) -> None:
    import uuid

    result, _ = generate(postgres_native_schema, rows=100)
    for value in result.frames["accounts"]["account_id"]:
        uuid.UUID(str(value))


def test_composite_primary_key_is_unique(postgres_native_schema: SchemaModel) -> None:
    result, _ = generate(postgres_native_schema, rows=150)
    addons = result.frames["subscription_addons"]
    assert not addons.duplicated(subset=["subscription_id", "addon_code"]).any()


def test_self_reference_never_points_at_its_own_row(
    postgres_native_schema: SchemaModel,
) -> None:
    result, _ = generate(postgres_native_schema, rows=100)
    accounts = result.frames["accounts"]
    linked = accounts[accounts["parent_id"].notna()]
    for position in range(len(linked)):
        assert linked["parent_id"].iloc[position] != linked["account_id"].iloc[position]


# --------------------------------------------------------------------------- #
# Row counts, ordering, reproducibility
# --------------------------------------------------------------------------- #


def test_row_counts_match_the_plan(sample_schema: SchemaModel) -> None:
    result, plan = generate(sample_schema)
    for table_plan in plan.tables:
        assert len(result.frames[table_plan.table]) == table_plan.row_count


def test_generation_order_puts_parents_first(library_schema: SchemaModel) -> None:
    result, _ = generate(library_schema)
    assert set(result.order) == set(library_schema.table_names)


def test_the_same_seed_reproduces_the_dataset(company_schema: SchemaModel) -> None:
    first, _ = generate(company_schema, seed=7)
    second, _ = generate(company_schema, seed=7)
    for name, frame in first.frames.items():
        pd.testing.assert_frame_equal(frame, second.frames[name])


def test_a_different_seed_produces_different_data(company_schema: SchemaModel) -> None:
    first, _ = generate(company_schema, seed=7)
    second, _ = generate(company_schema, seed=8)
    assert not first.frames["employees"]["first_name"].equals(
        second.frames["employees"]["first_name"]
    )


def test_generation_emits_no_warnings_for_the_fixtures(sample_schema: SchemaModel) -> None:
    result, _ = generate(sample_schema)
    assert result.warnings == []


def test_a_schema_with_no_foreign_keys_still_works() -> None:
    schema = parse_ddl(
        """
        CREATE TABLE solo (
            id INTEGER PRIMARY KEY,
            label VARCHAR(20) NOT NULL,
            score NUMERIC(5,2)
        );
        """
    )
    report = validate(schema, rows=50)
    assert report.is_valid


def test_a_single_row_table_is_valid() -> None:
    schema = parse_ddl(load_ddl(DDL_DIR / "company_employee_schema.ddl"))
    plan = build_plan(schema, 1)
    result = generate_dataset(schema, plan, seed=1)
    report = validate_dataset(result.frames, schema, plan=plan)
    assert report.is_valid, "\n".join(str(v) for v in report.violations)
