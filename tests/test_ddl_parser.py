"""Parser acceptance tests over the three shipped schemas.

Expected values here were verified by hand against the DDL files. They are the
M1 acceptance criteria: if any of these break, every downstream module is
building on a wrong schema.
"""

from __future__ import annotations

import pytest

from app.ddlparse import parse_ddl
from app.errors import DdlParseError
from app.models.schema import BaseType, CheckKind, SchemaModel

# (fixture name, table count) — counted by hand from the DDL files.
EXPECTED_TABLE_COUNTS = {
    "company_employee_schema": 7,
    "restrurants_schema": 7,
    "library_mgm_schema": 9,
}


def test_all_sample_schemas_parse(sample_schema: SchemaModel) -> None:
    assert sample_schema.tables


def test_table_counts(company_schema, restaurant_schema, library_schema) -> None:
    assert len(company_schema.tables) == 7
    assert len(restaurant_schema.tables) == 7
    assert len(library_schema.tables) == 9


def test_sample_schemas_are_detected_as_mysql(sample_schema: SchemaModel) -> None:
    """All three fixtures are MySQL despite the brief calling them PostgreSQL."""
    assert sample_schema.source_dialect == "mysql"


def test_native_postgres_is_detected_as_postgres(postgres_native_schema: SchemaModel) -> None:
    assert postgres_native_schema.source_dialect == "postgres"


def test_every_table_has_a_primary_key(sample_schema: SchemaModel) -> None:
    for table in sample_schema.tables:
        assert table.primary_key, f"{table.name} has no primary key"


def test_no_parser_warnings_for_sample_schemas(sample_schema: SchemaModel) -> None:
    """The shipped schemas must parse cleanly, with nothing silently skipped."""
    assert sample_schema.warnings == []


# --------------------------------------------------------------------------- #
# Columns and types
# --------------------------------------------------------------------------- #


def test_company_employee_columns(company_schema: SchemaModel) -> None:
    employees = company_schema.table("employees")
    assert employees is not None
    assert len(employees.columns) == 11

    email = employees.column("email")
    assert email is not None
    assert email.is_unique
    assert not email.nullable
    assert email.type.base is BaseType.VARCHAR
    assert email.type.length == 255

    salary = employees.column("salary")
    assert salary is not None
    assert salary.type.base is BaseType.NUMERIC
    assert (salary.type.precision, salary.type.scale) == (10, 2)

    middle_name = employees.column("middle_name")
    assert middle_name is not None and middle_name.nullable


def test_auto_increment_becomes_identity(company_schema: SchemaModel) -> None:
    companies = company_schema.table("companies")
    assert companies is not None
    company_id = companies.column("company_id")
    assert company_id is not None
    assert company_id.is_identity
    assert company_id.is_primary_key
    assert not company_id.nullable
    assert company_id.type.base is BaseType.INTEGER


def test_datetime_becomes_timestamp(restaurant_schema: SchemaModel) -> None:
    customers = restaurant_schema.table("customers")
    assert customers is not None
    registration = customers.column("registration_date")
    assert registration is not None
    assert registration.type.base is BaseType.TIMESTAMP
    assert registration.default == "CURRENT_TIMESTAMP"


def test_boolean_default_true(restaurant_schema: SchemaModel) -> None:
    menu = restaurant_schema.table("menu")
    assert menu is not None
    available = menu.column("available")
    assert available is not None
    assert available.type.base is BaseType.BOOLEAN
    assert available.default == "TRUE"


def test_explicit_null_keeps_column_nullable(restaurant_schema: SchemaModel) -> None:
    """`termination_date DATE NULL` must not be read as NOT NULL."""
    drivers = restaurant_schema.table("delivery_drivers")
    assert drivers is not None
    termination = drivers.column("termination_date")
    assert termination is not None
    assert termination.nullable


# --------------------------------------------------------------------------- #
# ENUM handling
# --------------------------------------------------------------------------- #


def test_inline_enum_becomes_varchar_with_allowed_values(company_schema: SchemaModel) -> None:
    employees = company_schema.table("employees")
    assert employees is not None
    status = employees.column("employment_status")
    assert status is not None
    assert status.type.base is BaseType.VARCHAR
    assert status.allowed_values == ["Full-time", "Part-time", "Contract", "Temporary"]
    assert not status.nullable
    # VARCHAR is sized to the widest member.
    assert status.type.length == len("Full-time")


def test_enum_with_default(company_schema: SchemaModel) -> None:
    reviews = company_schema.table("performance_reviews")
    assert reviews is not None
    status = reviews.column("review_status")
    assert status is not None
    assert status.allowed_values == ["Draft", "Final", "Approved"]
    assert status.default == "'Draft'"


def test_all_enum_columns_are_found(library_schema: SchemaModel) -> None:
    enum_columns = {
        f"{table.name}.{column.name}"
        for table in library_schema.tables
        for column in table.columns
        if column.allowed_values
    }
    assert enum_columns == {
        "books.format",
        "library_members.gender",
        "library_members.membership_type",
        "library_members.account_status",
        "book_inventory.condition",
        "book_loans.loan_status",
    }


# --------------------------------------------------------------------------- #
# Constraints
# --------------------------------------------------------------------------- #


def test_check_range_is_parsed(company_schema: SchemaModel) -> None:
    reviews = company_schema.table("performance_reviews")
    assert reviews is not None
    rating = reviews.column("rating")
    assert rating is not None
    assert len(rating.checks) == 1

    check = rating.checks[0]
    assert check.kind is CheckKind.RANGE
    assert check.min_value == 1
    assert check.max_value == 5
    assert check.columns == ["rating"]
    assert check.is_supported


def test_unique_columns(library_schema: SchemaModel) -> None:
    books = library_schema.table("books")
    assert books is not None
    isbn = books.column("isbn")
    assert isbn is not None
    assert isbn.is_unique and not isbn.nullable


def test_comment_annotated_column_is_not_a_foreign_key(company_schema: SchemaModel) -> None:
    """`manager_id INT, -- Foreign key to Employees` has no FK constraint.

    A parser that trusted comments would invent a relationship the schema does
    not declare.
    """
    departments = company_schema.table("departments")
    assert departments is not None
    assert departments.foreign_key_for("manager_id") is None
    manager_id = departments.column("manager_id")
    assert manager_id is not None
    assert manager_id.comment is not None
    assert "Foreign key to Employees" in manager_id.comment


# --------------------------------------------------------------------------- #
# Foreign keys
# --------------------------------------------------------------------------- #


def test_two_foreign_keys_to_the_same_parent(company_schema: SchemaModel) -> None:
    reviews = company_schema.table("performance_reviews")
    assert reviews is not None
    targets = [(fk.columns[0], fk.ref_table) for fk in reviews.foreign_keys]
    assert sorted(targets) == [
        ("employee_id", "employees"),
        ("reviewer_id", "employees"),
    ]


def test_forward_reference_resolves(library_schema: SchemaModel) -> None:
    """`Employees` references `Departments`, declared later in the same file."""
    employees = library_schema.table("employees")
    assert employees is not None
    fk = employees.foreign_key_for("department_id")
    assert fk is not None
    assert fk.ref_table == "departments"
    assert fk.ref_columns == ["department_id"]


def test_alter_table_foreign_key_is_applied(library_schema: SchemaModel) -> None:
    """The trailing ALTER TABLE adds Library_Branches.manager_id -> Employees."""
    branches = library_schema.table("library_branches")
    assert branches is not None
    fk = branches.foreign_key_for("manager_id")
    assert fk is not None
    assert fk.ref_table == "employees"
    assert fk.ref_columns == ["employee_id"]
    assert fk.from_alter
    assert fk.name == "FK_Library_Branches_ManagerID"


def test_every_foreign_key_resolves_to_a_real_table(sample_schema: SchemaModel) -> None:
    for table in sample_schema.tables:
        for fk in table.foreign_keys:
            target = sample_schema.table(fk.ref_table)
            assert target is not None, f"{table.name}.{fk.columns} -> {fk.ref_table}"
            for column in fk.ref_columns:
                assert target.column(column) is not None


def test_foreign_key_counts(company_schema, restaurant_schema, library_schema) -> None:
    """Counted by hand from the DDL files.

    company (8): departments.company_id, employees.department_id,
        projects.company_id, employee_projects.{employee_id, project_id},
        employee_benefits.employee_id, performance_reviews.{employee_id, reviewer_id}
    restaurants (7): orders.{customer_id, restaurant_id}, menu.restaurant_id,
        order_items.{order_id, menu_id}, reviews.{restaurant_id, customer_id}
    library (10): books.{author_id, publisher_id}, book_inventory.{book_id, branch_id},
        book_loans.{member_id, inventory_id}, employees.{department_id, branch_id},
        departments.manager_id, library_branches.manager_id (via ALTER)
    """

    def total(schema: SchemaModel) -> int:
        return sum(len(t.foreign_keys) for t in schema.tables)

    assert total(company_schema) == 8
    assert total(restaurant_schema) == 7
    assert total(library_schema) == 10


# --------------------------------------------------------------------------- #
# Native PostgreSQL constructs
# --------------------------------------------------------------------------- #


def test_create_type_enum_resolves(postgres_native_schema: SchemaModel) -> None:
    accounts = postgres_native_schema.table("accounts")
    assert accounts is not None
    tier = accounts.column("tier")
    assert tier is not None
    assert tier.allowed_values == ["free", "pro", "enterprise"]


def test_uuid_serial_and_timestamptz(postgres_native_schema: SchemaModel) -> None:
    accounts = postgres_native_schema.table("accounts")
    regions = postgres_native_schema.table("regions")
    assert accounts is not None and regions is not None

    assert accounts.column("account_id").type.base is BaseType.UUID
    assert accounts.column("created_at").type.base is BaseType.TIMESTAMPTZ
    assert accounts.column("metadata").type.base is BaseType.JSONB

    region_id = regions.column("region_id")
    assert region_id is not None
    assert region_id.type.base is BaseType.INTEGER
    assert region_id.is_identity, "SERIAL implies identity"


def test_composite_primary_key(postgres_native_schema: SchemaModel) -> None:
    addons = postgres_native_schema.table("subscription_addons")
    assert addons is not None
    assert addons.primary_key == ["subscription_id", "addon_code"]
    for name in addons.primary_key:
        assert not addons.column(name).nullable


def test_table_level_unique_constraint(postgres_native_schema: SchemaModel) -> None:
    regions = postgres_native_schema.table("regions")
    assert regions is not None
    assert regions.unique_constraints == [["code", "name"]]


def test_check_in_list_promotes_to_allowed_values(postgres_native_schema: SchemaModel) -> None:
    """A native-PostgreSQL enum idiom must behave exactly like a MySQL ENUM."""
    subscriptions = postgres_native_schema.table("subscriptions")
    assert subscriptions is not None
    status = subscriptions.column("status")
    assert status is not None
    assert status.allowed_values == ["active", "paused", "cancelled"]


def test_check_between_is_a_range(postgres_native_schema: SchemaModel) -> None:
    accounts = postgres_native_schema.table("accounts")
    assert accounts is not None
    seats = accounts.column("seat_count")
    assert seats is not None
    check = seats.checks[0]
    assert check.kind is CheckKind.RANGE
    assert (check.min_value, check.max_value) == (1, 500)


def test_one_sided_check_is_a_comparison(postgres_native_schema: SchemaModel) -> None:
    subscriptions = postgres_native_schema.table("subscriptions")
    assert subscriptions is not None
    price = subscriptions.column("monthly_price")
    assert price is not None
    check = price.checks[0]
    assert check.kind is CheckKind.COMPARISON
    assert check.min_value == 0
    assert check.max_value is None


def test_on_delete_cascade_is_captured(postgres_native_schema: SchemaModel) -> None:
    subscriptions = postgres_native_schema.table("subscriptions")
    assert subscriptions is not None
    fk = subscriptions.foreign_key_for("account_id")
    assert fk is not None
    assert fk.on_delete == "CASCADE"


def test_self_referencing_foreign_key(postgres_native_schema: SchemaModel) -> None:
    accounts = postgres_native_schema.table("accounts")
    assert accounts is not None
    assert len(accounts.self_referencing_fks) == 1
    assert accounts.self_referencing_fks[0].columns == ["parent_id"]


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql",
    ["", "   \n  ", "-- only a comment\n"],
)
def test_empty_input_raises_friendly_error(sql: str) -> None:
    with pytest.raises(DdlParseError) as excinfo:
        parse_ddl(sql)
    assert excinfo.value.hint


def test_no_tables_raises_friendly_error() -> None:
    with pytest.raises(DdlParseError) as excinfo:
        parse_ddl("SELECT 1;")
    assert "CREATE TABLE" in excinfo.value.message


def test_malformed_sql_raises_ddl_parse_error() -> None:
    with pytest.raises(DdlParseError):
        parse_ddl("CREATE TABLE broken (id INT,,,, PRIMARY KEY;;;(((")


def test_unknown_foreign_key_target_is_warned_not_fatal() -> None:
    schema = parse_ddl(
        """
        CREATE TABLE child (
            child_id INTEGER PRIMARY KEY,
            ghost_id INTEGER,
            FOREIGN KEY (ghost_id) REFERENCES ghost (ghost_id)
        );
        """
    )
    child = schema.table("child")
    assert child is not None
    assert child.foreign_keys == []
    assert any("ghost" in w for w in schema.warnings)
