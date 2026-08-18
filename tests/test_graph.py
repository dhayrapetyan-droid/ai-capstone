"""Dependency-ordering and cycle-breaking tests.

The library schema is the important case: it contains a real foreign-key cycle
that a naive topological sort cannot handle.
"""

from __future__ import annotations

import pytest

from app.ddlparse import build_dependency_graph, parse_ddl
from app.errors import CyclicDependencyError
from app.models.schema import SchemaModel

from .conftest import FIXTURE_DIR, load_ddl


def _assert_order_is_valid(schema: SchemaModel) -> None:
    """Every non-deferred, non-self foreign key must have its parent generated first."""
    graph = build_dependency_graph(schema)
    position = {name: index for index, name in enumerate(graph.order)}

    assert set(graph.order) == set(schema.table_names), "every table must be ordered"

    deferred = {(d.table, tuple(d.foreign_key.columns)) for d in graph.deferred}
    for table in schema.tables:
        for foreign_key in table.foreign_keys:
            if foreign_key.ref_table == table.name:
                continue  # self-reference, resolved in-table
            if (table.name, tuple(foreign_key.columns)) in deferred:
                continue
            assert position[foreign_key.ref_table] < position[table.name], (
                f"{table.name} is generated before its parent {foreign_key.ref_table}"
            )


def test_order_is_valid_for_all_sample_schemas(sample_schema: SchemaModel) -> None:
    _assert_order_is_valid(sample_schema)


def test_order_is_valid_for_native_postgres(postgres_native_schema: SchemaModel) -> None:
    _assert_order_is_valid(postgres_native_schema)


def test_acyclic_schemas_defer_nothing(company_schema, restaurant_schema) -> None:
    for schema in (company_schema, restaurant_schema):
        graph = build_dependency_graph(schema)
        assert graph.cycles == []
        assert graph.deferred == []
        assert not graph.has_cycles


def test_company_order_puts_parents_first(company_schema: SchemaModel) -> None:
    order = build_dependency_graph(company_schema).order
    assert order.index("companies") < order.index("departments")
    assert order.index("departments") < order.index("employees")
    assert order.index("employees") < order.index("performance_reviews")
    assert order.index("projects") < order.index("employee_projects")


# --------------------------------------------------------------------------- #
# Cycles — the library schema
# --------------------------------------------------------------------------- #


def test_library_cycle_is_detected(library_schema: SchemaModel) -> None:
    """employees <-> departments and employees <-> library_branches form one SCC."""
    graph = build_dependency_graph(library_schema)
    assert graph.has_cycles
    assert graph.cycles == [["departments", "employees", "library_branches"]]


def test_library_cycle_is_broken_by_nullable_deferral(library_schema: SchemaModel) -> None:
    graph = build_dependency_graph(library_schema)
    deferred = {(d.table, tuple(d.foreign_key.columns)) for d in graph.deferred}

    # Two edges are enough to make the three-table component acyclic.
    assert len(graph.deferred) == 2
    assert deferred == {("employees", ("branch_id",)), ("departments", ("manager_id",))}

    # Everything deferred must actually be nullable, or it could not be left NULL.
    for entry in graph.deferred:
        table = library_schema.table(entry.table)
        assert table is not None
        for column_name in entry.foreign_key.columns:
            column = table.column(column_name)
            assert column is not None and column.nullable


def test_deferred_column_lookup(library_schema: SchemaModel) -> None:
    graph = build_dependency_graph(library_schema)
    assert graph.deferred_columns("employees") == {"branch_id"}
    assert graph.deferred_columns("departments") == {"manager_id"}
    assert graph.deferred_columns("books") == set()
    assert graph.is_deferred("employees", "branch_id")
    assert not graph.is_deferred("employees", "department_id")


def test_non_deferred_library_fks_still_ordered(library_schema: SchemaModel) -> None:
    """employees.department_id is NOT deferred, so departments must come first."""
    graph = build_dependency_graph(library_schema)
    position = {name: index for index, name in enumerate(graph.order)}
    assert position["departments"] < position["employees"]
    assert position["employees"] < position["library_branches"]


def test_unbreakable_cycle_raises_with_the_cycle_named() -> None:
    schema = parse_ddl(load_ddl(FIXTURE_DIR / "cyclic_hard.sql"))
    with pytest.raises(CyclicDependencyError) as excinfo:
        build_dependency_graph(schema)

    error = excinfo.value
    assert error.detail is not None
    assert "alpha" in error.detail and "beta" in error.detail
    assert error.hint  # the user is told how to fix it


# --------------------------------------------------------------------------- #
# Self-references
# --------------------------------------------------------------------------- #


def test_self_reference_is_not_treated_as_a_cycle(postgres_native_schema: SchemaModel) -> None:
    """accounts.parent_id -> accounts is resolved in-table, not by deferral."""
    graph = build_dependency_graph(postgres_native_schema)
    assert graph.cycles == []
    assert graph.deferred == []
    assert len(graph.self_references) == 1
    assert graph.self_references[0].table == "accounts"
    assert graph.self_references[0].foreign_key.columns == ["parent_id"]


def test_two_fks_to_same_parent_is_not_a_cycle(company_schema: SchemaModel) -> None:
    """performance_reviews has two FKs into employees; that is not a cycle."""
    graph = build_dependency_graph(company_schema)
    assert graph.cycles == []
    order = graph.order
    assert order.index("employees") < order.index("performance_reviews")


def test_order_is_deterministic(library_schema: SchemaModel) -> None:
    first = build_dependency_graph(library_schema).order
    second = build_dependency_graph(library_schema).order
    assert first == second
