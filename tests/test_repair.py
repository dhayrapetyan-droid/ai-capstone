"""Fault injection: break generated data deliberately, then repair it.

Validation is only useful if failures are actually fixed, so each test damages a
clean dataset in one specific way and asserts that repair restores validity
without an LLM call.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from app.generation.engine import generate_dataset, set_column
from app.generation.heuristic import build_heuristic_plan
from app.generation.reconcile import reconcile_plan
from app.generation.repair import repair_dataset
from app.generation.validator import ViolationKind, validate_dataset
from app.models.schema import SchemaModel

ROWS = 150


@pytest.fixture
def dataset(company_schema: SchemaModel):
    """A clean, valid company dataset that each test then damages."""
    plan = reconcile_plan(
        build_heuristic_plan(company_schema, ROWS), company_schema, base_rows=ROWS
    ).plan
    result = generate_dataset(company_schema, plan, seed=42)
    assert validate_dataset(result.frames, company_schema, plan=plan).is_valid
    return result.frames, plan


def _repair(frames, schema, plan):
    return repair_dataset(frames, schema, plan, seed=42)


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #


def test_duplicate_unique_values_are_repaired(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[5], "email"] = employees.at[employees.index[0], "email"]
    employees.loc[employees.index[9], "email"] = employees.at[employees.index[0], "email"]

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.UNIQUE_DUPLICATE)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    assert result.passes <= 3
    assert frames["employees"]["email"].is_unique
    assert any("email" in action for action in result.actions)


def test_duplicate_primary_keys_are_repaired(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[3], "employee_id"] = employees.at[
        employees.index[0], "employee_id"
    ]

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    assert not frames["employees"].duplicated(subset=["employee_id"]).any()


# --------------------------------------------------------------------------- #
# Foreign keys
# --------------------------------------------------------------------------- #


def test_dangling_foreign_keys_are_repointed(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[:10], "department_id"] = 999_999

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.FOREIGN_KEY_DANGLING)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    valid = set(frames["departments"]["department_id"].tolist())
    assert set(frames["employees"]["department_id"].tolist()) <= valid


def test_both_a_duplicate_and_a_dangling_key_repair_together(
    dataset, company_schema
) -> None:
    """The brief's fault-injection case: two different failures, one repair run."""
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[5], "email"] = employees.at[employees.index[0], "email"]
    employees.loc[employees.index[7], "department_id"] = 424_242

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.count >= 2

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    assert result.passes <= 3
    assert frames["employees"]["email"].is_unique
    valid = set(frames["departments"]["department_id"].tolist())
    assert set(frames["employees"]["department_id"].tolist()) <= valid


# --------------------------------------------------------------------------- #
# Nullability and domains
# --------------------------------------------------------------------------- #


def test_nulls_in_a_not_null_column_are_filled(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[:8], "hire_date"] = None

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    assert frames["employees"]["hire_date"].notna().all()


def test_illegal_enum_values_are_replaced(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[:5], "employment_status"] = "Freelance"

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.NOT_IN_ALLOWED_VALUES)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    allowed = set(company_schema.table("employees").column("employment_status").allowed_values)
    assert set(frames["employees"]["employment_status"].tolist()) <= allowed


# --------------------------------------------------------------------------- #
# Ranges and lengths
# --------------------------------------------------------------------------- #


def test_values_violating_a_check_are_clamped(dataset, company_schema) -> None:
    frames, plan = dataset
    reviews = frames["performance_reviews"]
    set_column(reviews, "rating", [99] * len(reviews))

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.CHECK_FAILED)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    ratings = [int(v) for v in frames["performance_reviews"]["rating"]]
    assert max(ratings) <= 5 and min(ratings) >= 1


def test_numbers_beyond_the_type_limit_are_clamped(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[:3], "salary"] = Decimal("999999999999.99")

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    bounds = company_schema.table("employees").column("salary").type.value_bounds()
    for value in frames["employees"]["salary"].dropna():
        assert Decimal(str(value)) <= bounds[1]


def test_over_long_text_is_truncated(dataset, company_schema) -> None:
    frames, plan = dataset
    employees = frames["employees"]
    employees.loc[employees.index[:4], "job_title"] = "x" * 500

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.TEXT_TOO_LONG)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    limit = company_schema.table("employees").column("job_title").type.max_text_length()
    for value in frames["employees"]["job_title"].dropna():
        assert len(str(value)) <= limit


def test_a_broken_row_level_rule_is_reapplied(dataset, company_schema) -> None:
    frames, plan = dataset
    reviews = frames["performance_reviews"]
    set_column(reviews, "reviewer_id", reviews["employee_id"].tolist())

    before = validate_dataset(frames, company_schema, plan=plan)
    assert before.by_kind(ViolationKind.RELATION_RULE)

    result = _repair(frames, company_schema, plan)

    assert result.succeeded, result.report.summary()
    repaired = frames["performance_reviews"]
    assert not (repaired["employee_id"] == repaired["reviewer_id"]).any()


# --------------------------------------------------------------------------- #
# Behaviour of the repair loop itself
# --------------------------------------------------------------------------- #


def test_repairing_valid_data_changes_nothing(dataset, company_schema) -> None:
    frames, plan = dataset
    before = {name: frame.copy() for name, frame in frames.items()}

    result = _repair(frames, company_schema, plan)

    assert result.succeeded
    assert result.passes == 0
    assert result.actions == []
    for name, frame in frames.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_repair_stops_rather_than_looping_on_the_unfixable(dataset, company_schema) -> None:
    """A structural failure has no value-level fix; repair must not spin."""
    frames, plan = dataset
    frames["employees"] = frames["employees"].iloc[0:0]

    result = repair_dataset(frames, company_schema, plan, seed=42, max_passes=3)

    assert not result.succeeded
    assert result.passes <= 3


def test_repair_is_deterministic(dataset, company_schema) -> None:
    frames, plan = dataset
    frames["employees"].loc[frames["employees"].index[:6], "department_id"] = 999_999
    copy = {name: frame.copy() for name, frame in frames.items()}

    first = repair_dataset(frames, company_schema, plan, seed=99)
    second = repair_dataset(copy, company_schema, plan, seed=99)

    assert first.succeeded and second.succeeded
    for name in frames:
        pd.testing.assert_frame_equal(frames[name], copy[name])
