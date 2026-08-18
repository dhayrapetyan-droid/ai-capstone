"""DDL parsing: SQL text -> normalised PostgreSQL schema model and generation order."""

from app.ddlparse.graph import (
    DeferredForeignKey,
    DependencyGraph,
    SelfReference,
    build_dependency_graph,
)
from app.ddlparse.parser import parse_ddl

__all__ = [
    "DependencyGraph",
    "DeferredForeignKey",
    "SelfReference",
    "build_dependency_graph",
    "parse_ddl",
]
