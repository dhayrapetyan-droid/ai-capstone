"""Table dependency graph, cycle breaking, and generation ordering.

Foreign keys impose an ordering on data generation: a child row can only
reference a parent row that already exists. A topological sort gives that order —
except when the foreign keys form a cycle, which the sample library schema
genuinely does:

    employees.department_id  -> departments.department_id
    departments.manager_id   -> employees.employee_id

    employees.branch_id            -> library_branches.branch_id
    library_branches.manager_id    -> employees.employee_id   (added via ALTER)

The strategy is **nullable deferral**. Every foreign key in those cycles is
nullable, so we drop the minimum number of nullable edges needed to make the
graph acyclic, generate in the resulting order with those columns left NULL, and
fill them in a post-generation pass once both tables are populated. This is
deterministic, needs no deferred database constraints, and is exactly what a
human would do by hand.

Two cases are deliberately *not* cycles:

* A self-referencing foreign key (``performance_reviews.reviewer_id`` pointing at
  ``employees``, or a table pointing at itself) is resolved within the table by
  sampling from the primary keys generated moments earlier in the same pass.
* A table referencing the same parent twice is just two edges between the same
  pair of nodes.

If a cycle contains no nullable foreign key it cannot be broken this way, and we
raise ``CyclicDependencyError`` naming the exact cycle rather than guessing.
"""

from __future__ import annotations

import networkx as nx
from pydantic import BaseModel, Field

from app.errors import CyclicDependencyError
from app.models.schema import ForeignKey, SchemaModel


class DeferredForeignKey(BaseModel):
    """A foreign key removed from the ordering, to be filled after generation."""

    table: str
    foreign_key: ForeignKey
    #: The cycle this edge was chosen to break, for tracing and UI display.
    cycle: list[str] = Field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return self.foreign_key.columns


class SelfReference(BaseModel):
    """A foreign key from a table to itself; resolved in-table, not deferred."""

    table: str
    foreign_key: ForeignKey


class DependencyGraph(BaseModel):
    """The result of analysing a schema's foreign-key structure."""

    #: Table names in a safe generation order: every parent precedes its children.
    order: list[str] = Field(default_factory=list)
    #: Foreign keys excluded from the ordering, filled by a post-generation pass.
    deferred: list[DeferredForeignKey] = Field(default_factory=list)
    #: Self-referencing foreign keys, resolved within their own table.
    self_references: list[SelfReference] = Field(default_factory=list)
    #: Strongly connected components with more than one table, for reporting.
    cycles: list[list[str]] = Field(default_factory=list)

    @property
    def has_cycles(self) -> bool:
        return bool(self.cycles)

    def deferred_columns(self, table: str) -> set[str]:
        """Columns of ``table`` that must be left NULL during the main pass."""
        return {
            column
            for deferred in self.deferred
            if deferred.table == table
            for column in deferred.columns
        }

    def is_deferred(self, table: str, column: str) -> bool:
        return column in self.deferred_columns(table)


def _is_nullable(schema: SchemaModel, table_name: str, foreign_key: ForeignKey) -> bool:
    """A foreign key is deferrable only if every one of its columns accepts NULL."""
    table = schema.table(table_name)
    if table is None:
        return False
    for column_name in foreign_key.columns:
        column = table.column(column_name)
        if column is None or not column.nullable:
            return False
    return True


def _describe_cycle(path: list[str]) -> str:
    return " -> ".join([*path, path[0]])


def build_dependency_graph(schema: SchemaModel) -> DependencyGraph:
    """Analyse foreign keys and produce a safe generation order.

    Raises:
        CyclicDependencyError: a foreign-key cycle contains no nullable column
            and therefore cannot be broken by deferral.
    """
    result = DependencyGraph()

    graph: nx.DiGraph = nx.DiGraph()
    graph.add_nodes_from(schema.table_names)

    # Edge parent -> child, so a topological sort yields parents first.
    # Multiple foreign keys between the same pair collapse into one edge; we keep
    # them all on the edge so cycle breaking can pick a nullable one.
    for table in schema.tables:
        for foreign_key in table.foreign_keys:
            if foreign_key.ref_table == table.name:
                result.self_references.append(
                    SelfReference(table=table.name, foreign_key=foreign_key)
                )
                continue
            if graph.has_edge(foreign_key.ref_table, table.name):
                graph[foreign_key.ref_table][table.name]["fks"].append(foreign_key)
            else:
                graph.add_edge(foreign_key.ref_table, table.name, fks=[foreign_key])

    result.cycles = [
        sorted(component)
        for component in nx.strongly_connected_components(graph)
        if len(component) > 1
    ]

    # Break cycles one at a time, always preferring a nullable foreign key.
    while True:
        try:
            cycle_edges = nx.find_cycle(graph, orientation="original")
        except nx.NetworkXNoCycle:
            break

        path = [parent for parent, _child, _key in cycle_edges]

        chosen: tuple[str, str, ForeignKey] | None = None
        for parent, child, _key in cycle_edges:
            for foreign_key in graph[parent][child]["fks"]:
                if _is_nullable(schema, child, foreign_key):
                    chosen = (parent, child, foreign_key)
                    break
            if chosen:
                break

        if chosen is None:
            raise CyclicDependencyError(
                "The schema contains a circular foreign-key dependency that cannot be "
                "resolved automatically.",
                detail=(
                    f"Cycle: {_describe_cycle(path)}. Every foreign key in this cycle is "
                    f"NOT NULL, so no table in it can be populated first."
                ),
            )

        parent, child, foreign_key = chosen
        result.deferred.append(
            DeferredForeignKey(table=child, foreign_key=foreign_key, cycle=path)
        )

        remaining = [fk for fk in graph[parent][child]["fks"] if fk is not foreign_key]
        if remaining:
            graph[parent][child]["fks"] = remaining
        else:
            graph.remove_edge(parent, child)

    # Stable ordering: among equally valid positions, keep the schema's own order
    # so output is reproducible and reads naturally in the UI.
    position = {name: index for index, name in enumerate(schema.table_names)}
    result.order = list(nx.lexicographical_topological_sort(graph, key=position.get))

    return result
