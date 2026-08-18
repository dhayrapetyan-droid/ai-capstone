"""Unit tests for type normalisation, dialect detection, and the CHECK subset.

These exercise the pieces directly, including cases none of the shipped schemas
contain (TINYINT(1), SET, unsupported CHECK expressions).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from app.ddlparse.checks import parse_check_constraint
from app.ddlparse.normalize import detect_dialect, normalize_type
from app.ddlparse.parser import parse_ddl
from app.models.schema import BaseType, CheckKind


def _type_of(sql_type: str, dialect: str = "postgres"):
    """Normalise a bare type expression, e.g. 'DECIMAL(10,2)'."""
    parsed = sqlglot.parse_one(f"CREATE TABLE t (c {sql_type})", read=dialect)
    column = parsed.this.expressions[0]
    return normalize_type(column.args.get("kind"))


def _check_of(expression: str, column: str | None = None):
    parsed = sqlglot.parse_one(f"SELECT 1 WHERE {expression}", read="postgres")
    return parse_check_constraint(parsed.args["where"].this, default_column=column)


# --------------------------------------------------------------------------- #
# Type normalisation
# --------------------------------------------------------------------------- #


def test_mysql_types_map_to_postgres() -> None:
    assert _type_of("DATETIME", "mysql").base is BaseType.TIMESTAMP
    assert _type_of("DECIMAL(10,2)").base is BaseType.NUMERIC
    assert _type_of("MEDIUMINT", "mysql").base is BaseType.INTEGER
    assert _type_of("LONGTEXT", "mysql").base is BaseType.TEXT
    assert _type_of("MEDIUMTEXT", "mysql").base is BaseType.TEXT


def test_tinyint_1_is_a_boolean() -> None:
    """MySQL's boolean idiom. Plain TINYINT stays an integer."""
    assert _type_of("TINYINT(1)", "mysql").base is BaseType.BOOLEAN
    assert _type_of("TINYINT", "mysql").base is BaseType.SMALLINT


def test_numeric_parameters_are_captured() -> None:
    salary = _type_of("DECIMAL(12,2)")
    assert (salary.precision, salary.scale) == (12, 2)
    assert salary.render_pg() == "NUMERIC(12,2)"

    name = _type_of("VARCHAR(80)")
    assert name.length == 80
    assert name.render_pg() == "VARCHAR(80)"


def test_serial_family_maps_to_integers() -> None:
    assert _type_of("SERIAL").base is BaseType.INTEGER
    assert _type_of("BIGSERIAL").base is BaseType.BIGINT
    assert _type_of("SMALLSERIAL").base is BaseType.SMALLINT


def test_enum_becomes_sized_varchar_with_values() -> None:
    result = _type_of("ENUM('a', 'bbbb', 'cc')", "mysql")
    assert result.base is BaseType.VARCHAR
    assert result.allowed_values == ["a", "bbbb", "cc"]
    assert result.length == 4  # widest member


def test_unknown_type_degrades_to_text_without_raising() -> None:
    assert _type_of("SOME_EXOTIC_TYPE").base is BaseType.TEXT


def test_render_pg_omits_absent_parameters() -> None:
    from app.models.schema import SqlType

    assert SqlType(base=BaseType.VARCHAR).render_pg() == "VARCHAR"
    assert SqlType(base=BaseType.TEXT).render_pg() == "TEXT"
    assert SqlType(base=BaseType.DOUBLE).render_pg() == "DOUBLE PRECISION"


# --------------------------------------------------------------------------- #
# Dialect detection
# --------------------------------------------------------------------------- #


def test_auto_increment_signals_mysql() -> None:
    statements = sqlglot.parse(
        "CREATE TABLE t (id INT PRIMARY KEY AUTO_INCREMENT);", read="mysql"
    )
    assert detect_dialect(statements) == "mysql"


def test_inline_enum_signals_mysql() -> None:
    statements = sqlglot.parse("CREATE TABLE t (c ENUM('a','b'));", read="mysql")
    assert detect_dialect(statements) == "mysql"


def test_serial_and_jsonb_signal_postgres() -> None:
    statements = sqlglot.parse(
        "CREATE TABLE t (id SERIAL PRIMARY KEY, payload JSONB);", read="postgres"
    )
    assert detect_dialect(statements) == "postgres"


def test_neutral_ddl_is_unknown() -> None:
    statements = sqlglot.parse("CREATE TABLE t (id INTEGER, name VARCHAR(10));")
    assert detect_dialect(statements) == "unknown"


# --------------------------------------------------------------------------- #
# CHECK subset
# --------------------------------------------------------------------------- #


def test_two_sided_conjunction_folds_into_a_range() -> None:
    check = _check_of("rating >= 1 AND rating <= 5")
    assert check.kind is CheckKind.RANGE
    assert (check.min_value, check.max_value) == (1, 5)
    assert check.columns == ["rating"]


def test_between_is_a_range() -> None:
    check = _check_of("age BETWEEN 25 AND 45")
    assert check.kind is CheckKind.RANGE
    assert (check.min_value, check.max_value) == (25, 45)


def test_in_list_captures_values() -> None:
    check = _check_of("status IN ('active', 'paused')")
    assert check.kind is CheckKind.IN_LIST
    assert check.values == ["active", "paused"]


def test_one_sided_comparison() -> None:
    lower = _check_of("price >= 0")
    assert lower.kind is CheckKind.COMPARISON
    assert lower.min_value == 0 and lower.max_value is None

    upper = _check_of("discount < 100")
    assert upper.kind is CheckKind.COMPARISON
    assert upper.max_value == 100 and upper.min_value is None


def test_negative_literals_are_handled() -> None:
    check = _check_of("balance >= -50")
    assert check.min_value == -50


def test_column_to_column_comparison_is_an_ordering_rule() -> None:
    check = _check_of("start_date <= end_date")
    assert check.kind is CheckKind.COLUMN_ORDER
    assert check.columns == ["start_date", "end_date"]
    assert check.operator == "<="


def test_unsupported_check_is_flagged_but_preserved() -> None:
    check = _check_of("upper(name) LIKE 'A%'")
    assert check.kind is CheckKind.UNSUPPORTED
    assert not check.is_supported
    assert check.raw_sql  # still emitted into the generated PostgreSQL


def test_unsupported_check_raises_a_warning_not_an_error() -> None:
    schema = parse_ddl(
        """
        CREATE TABLE t (
            id INTEGER PRIMARY KEY,
            name VARCHAR(50) CHECK (upper(name) LIKE 'A%')
        );
        """
    )
    table = schema.table("t")
    assert table is not None
    assert table.column("name").checks[0].kind is CheckKind.UNSUPPORTED
    assert any("CHECK" in w for w in schema.warnings)
    # The constraint still reaches PostgreSQL, so the database stays the arbiter.
    assert "LIKE" in schema.render_create_tables()


def test_column_level_check_without_a_named_column_is_attributed() -> None:
    parsed = sqlglot.parse_one("SELECT 1 WHERE upper(x) = 'A'", read="postgres")
    check = parse_check_constraint(parsed.args["where"].this, default_column="x")
    assert "x" in check.columns


def test_check_predicate_single_column_helper() -> None:
    assert _check_of("rating >= 1 AND rating <= 5").column == "rating"
    assert _check_of("start_date <= end_date").column is None


def test_supported_flag(company_schema) -> None:
    """Every CHECK in the shipped schemas is in the supported subset."""
    for table in company_schema.tables:
        for check in table.all_checks:
            assert check.is_supported, check.raw_sql


def test_exp_import_is_used() -> None:
    """Guard against the sqlglot AST shape changing under us."""
    assert issubclass(exp.Between, exp.Expression)
