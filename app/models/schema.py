"""The internal schema model — deterministic truth about a relational schema.

This is the contract between the DDL parser and everything downstream. It is
dialect-free: MySQL and PostgreSQL input both normalise into the same shape, and
``render_postgres_ddl`` emits valid PostgreSQL regardless of where the DDL came
from.

Two deliberate design choices:

* ``ENUM(...)`` is folded into ``VARCHAR + allowed_values`` rather than a native
  PostgreSQL enum type. This avoids ``CREATE TYPE`` ordering and name collisions
  across dataset schemas, keeps CSV export round-trippable, and makes
  natural-language edits a plain string write. Generation and validation treat
  ``allowed_values`` exactly as they would a native enum.
* Foreign keys are rendered as separate ``ALTER TABLE ... ADD CONSTRAINT``
  statements, never inline. That makes the emitted DDL insensitive to table
  ordering (so cyclic schemas render fine) and matches the load path used at
  persistence time: create tables, bulk-COPY, then add constraints so the
  database itself proves referential integrity.
"""

from __future__ import annotations

import json
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def quote_ident(name: str) -> str:
    """Double-quote an identifier for PostgreSQL, escaping embedded quotes.

    Always applied. Several fixture columns (``condition``, ``role``, ``language``)
    collide with SQL keywords in at least one dialect, so unquoted output is never
    safe.
    """
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def quote_literal(value: str) -> str:
    """Single-quote a string literal for PostgreSQL DDL (CHECK lists, defaults)."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


class BaseType(StrEnum):
    """Normalised PostgreSQL base types. Every input type maps onto one of these."""

    SMALLINT = "SMALLINT"
    INTEGER = "INTEGER"
    BIGINT = "BIGINT"
    NUMERIC = "NUMERIC"
    REAL = "REAL"
    DOUBLE = "DOUBLE PRECISION"
    VARCHAR = "VARCHAR"
    CHAR = "CHAR"
    TEXT = "TEXT"
    BOOLEAN = "BOOLEAN"
    DATE = "DATE"
    TIME = "TIME"
    TIMESTAMP = "TIMESTAMP"
    TIMESTAMPTZ = "TIMESTAMPTZ"
    UUID = "UUID"
    JSONB = "JSONB"
    BYTEA = "BYTEA"
    INET = "INET"

    @property
    def is_integer(self) -> bool:
        return self in {BaseType.SMALLINT, BaseType.INTEGER, BaseType.BIGINT}

    @property
    def is_numeric(self) -> bool:
        return self.is_integer or self in {BaseType.NUMERIC, BaseType.REAL, BaseType.DOUBLE}

    @property
    def is_textual(self) -> bool:
        return self in {BaseType.VARCHAR, BaseType.CHAR, BaseType.TEXT}

    @property
    def is_temporal(self) -> bool:
        return self in {
            BaseType.DATE,
            BaseType.TIME,
            BaseType.TIMESTAMP,
            BaseType.TIMESTAMPTZ,
        }


#: Inclusive bounds for PostgreSQL integer types.
_INT_BOUNDS: dict[BaseType, tuple[int, int]] = {
    BaseType.SMALLINT: (-32_768, 32_767),
    BaseType.INTEGER: (-2_147_483_648, 2_147_483_647),
    BaseType.BIGINT: (-9_223_372_036_854_775_808, 9_223_372_036_854_775_807),
}


class SqlType(BaseModel):
    """A normalised column type plus everything needed to generate values for it."""

    base: BaseType
    length: int | None = None  # VARCHAR(n) / CHAR(n)
    precision: int | None = None  # NUMERIC(p, s)
    scale: int | None = None
    #: Populated from an inline ENUM or from a ``CHECK col IN (...)`` predicate.
    allowed_values: list[str] | None = None
    #: The type as written in the source DDL, kept for display and diagnostics.
    source_type: str | None = None

    def render_pg(self) -> str:
        """Render the PostgreSQL type declaration."""
        if self.base in (BaseType.VARCHAR, BaseType.CHAR) and self.length:
            return f"{self.base.value}({self.length})"
        if self.base is BaseType.NUMERIC and self.precision is not None:
            if self.scale is not None:
                return f"NUMERIC({self.precision},{self.scale})"
            return f"NUMERIC({self.precision})"
        return self.base.value

    def value_bounds(self) -> tuple[Decimal, Decimal] | None:
        """Widest value the type can physically hold, or None if not numeric.

        This is what stops a naive generator producing a 7-star rating: the
        fixture column ``Restaurants.rating NUMERIC(3,2)`` bounds at ±9.99, and a
        semantic cap of 5.0 has to be applied on top by the generation plan.
        """
        if self.base.is_integer:
            lo, hi = _INT_BOUNDS[self.base]
            return Decimal(lo), Decimal(hi)
        if self.base is BaseType.NUMERIC and self.precision is not None:
            scale = self.scale or 0
            # NUMERIC(p,s) holds at most p digits, s of them after the point.
            limit = Decimal(10) ** (self.precision - scale) - (Decimal(10) ** -scale)
            return -limit, limit
        if self.base in (BaseType.REAL, BaseType.DOUBLE):
            return Decimal("-1e37"), Decimal("1e37")
        return None

    def max_text_length(self) -> int | None:
        """Character limit for textual types, or None when unbounded (TEXT)."""
        if self.base in (BaseType.VARCHAR, BaseType.CHAR):
            return self.length
        return None


class CheckKind(StrEnum):
    RANGE = "range"  # col BETWEEN a AND b, or col >= a AND col <= b
    IN_LIST = "in_list"  # col IN ('a', 'b')
    COMPARISON = "comparison"  # col > a  (one-sided)
    COLUMN_ORDER = "column_order"  # col_a <= col_b  (two columns, same row)
    UNSUPPORTED = "unsupported"  # recognised but not modelled; still emitted to PG


class CheckPredicate(BaseModel):
    """A CHECK constraint, in the restricted subset the generator can satisfy.

    ``raw_sql`` is always preserved and always emitted into the generated
    PostgreSQL, even for ``UNSUPPORTED`` predicates. The database therefore stays
    the final arbiter: if the generator fails to satisfy a check it could not
    model, the constraint creation fails loudly rather than passing silently.
    """

    kind: CheckKind
    raw_sql: str
    #: Columns the predicate constrains. Empty when the expression is opaque.
    columns: list[str] = Field(default_factory=list)
    min_value: Decimal | None = None
    max_value: Decimal | None = None
    values: list[str] | None = None
    #: For COLUMN_ORDER: the operator relating columns[0] to columns[1].
    operator: str | None = None

    @property
    def is_supported(self) -> bool:
        return self.kind is not CheckKind.UNSUPPORTED

    @property
    def column(self) -> str | None:
        """Convenience for single-column predicates."""
        return self.columns[0] if len(self.columns) == 1 else None


class Column(BaseModel):
    name: str
    type: SqlType
    nullable: bool = True
    is_primary_key: bool = False
    is_unique: bool = False
    #: True for AUTO_INCREMENT / SERIAL / GENERATED AS IDENTITY.
    is_identity: bool = False
    #: Rendered PostgreSQL default expression, e.g. "CURRENT_TIMESTAMP" or "'Draft'".
    default: str | None = None
    checks: list[CheckPredicate] = Field(default_factory=list)
    #: Trailing ``--`` comment on the column's line in the source DDL.
    comment: str | None = None
    original_name: str | None = None

    @property
    def allowed_values(self) -> list[str] | None:
        """Enum-like domain, whether it came from ENUM or from a CHECK ... IN list."""
        if self.type.allowed_values:
            return self.type.allowed_values
        for check in self.checks:
            if check.kind is CheckKind.IN_LIST and check.values:
                return check.values
        return None

    def render_pg(self) -> str:
        """Render this column's definition inside a CREATE TABLE."""
        parts = [quote_ident(self.name), self.type.render_pg()]
        if self.is_identity:
            # BY DEFAULT (not ALWAYS): the loader COPYs explicit primary-key values.
            # Identity columns are implicitly NOT NULL, so we omit it here.
            parts.append("GENERATED BY DEFAULT AS IDENTITY")
            return " ".join(parts)
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        if not self.nullable:
            parts.append("NOT NULL")
        return " ".join(parts)


class ForeignKey(BaseModel):
    """A resolved foreign key. Composite-capable."""

    columns: list[str]
    ref_table: str
    ref_columns: list[str]
    name: str | None = None
    on_delete: str | None = None
    on_update: str | None = None
    #: True when the constraint arrived via ALTER TABLE rather than CREATE TABLE.
    from_alter: bool = False

    @field_validator("ref_columns")
    @classmethod
    def _same_arity(cls, v: list[str], info: Any) -> list[str]:
        columns = info.data.get("columns")
        if columns is not None and len(columns) != len(v):
            raise ValueError(
                f"foreign key arity mismatch: {len(columns)} local vs {len(v)} referenced"
            )
        return v

    def constraint_name(self, table: str) -> str:
        return self.name or f"fk_{table}_{'_'.join(self.columns)}"


class Table(BaseModel):
    name: str  # canonical, lowercased
    original_name: str
    columns: list[Column] = Field(default_factory=list)
    primary_key: list[str] = Field(default_factory=list)
    unique_constraints: list[list[str]] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    #: Table-level CHECKs. Column-level ones live on the Column.
    checks: list[CheckPredicate] = Field(default_factory=list)
    comment: str | None = None

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> Column | None:
        lowered = name.lower()
        return next((c for c in self.columns if c.name == lowered), None)

    @property
    def fk_columns(self) -> set[str]:
        """Every column participating in any foreign key."""
        return {col for fk in self.foreign_keys for col in fk.columns}

    def foreign_key_for(self, column: str) -> ForeignKey | None:
        return next((fk for fk in self.foreign_keys if column in fk.columns), None)

    @property
    def self_referencing_fks(self) -> list[ForeignKey]:
        return [fk for fk in self.foreign_keys if fk.ref_table == self.name]

    @property
    def all_checks(self) -> list[CheckPredicate]:
        return [chk for col in self.columns for chk in col.checks] + self.checks


class SchemaModel(BaseModel):
    """A complete parsed schema, plus whatever the parser had to skip."""

    tables: list[Table] = Field(default_factory=list)
    source_dialect: str = "unknown"  # "postgres" | "mysql" | "unknown"
    #: Human-readable notes about constructs that were skipped or rewritten.
    #: Surfaced in the UI as non-blocking warnings so the user knows exactly
    #: what was ignored.
    warnings: list[str] = Field(default_factory=list)

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def table(self, name: str) -> Table | None:
        lowered = name.lower()
        return next((t for t in self.tables if t.name == lowered), None)

    # ------------------------------------------------------------------ LLM --

    def to_compact_json(self) -> str:
        """A token-efficient schema description — this is what Gemini sees.

        Deliberately excludes anything the model does not need for semantic
        reasoning (identity flags, constraint names, source types). No data ever
        appears here, only structure.
        """
        payload: list[dict[str, Any]] = []
        for table in self.tables:
            fk_by_col = {
                col: f"{fk.ref_table}.{ref}"
                for fk in table.foreign_keys
                for col, ref in zip(fk.columns, fk.ref_columns, strict=True)
            }
            columns: list[dict[str, Any]] = []
            for col in table.columns:
                entry: dict[str, Any] = {"name": col.name, "type": col.type.render_pg()}
                if not col.nullable:
                    entry["required"] = True
                if col.is_primary_key:
                    entry["pk"] = True
                if col.is_unique:
                    entry["unique"] = True
                if col.name in fk_by_col:
                    entry["fk"] = fk_by_col[col.name]
                if col.allowed_values:
                    entry["allowed"] = col.allowed_values
                for chk in col.checks:
                    if chk.kind is CheckKind.RANGE:
                        entry["range"] = [
                            float(chk.min_value) if chk.min_value is not None else None,
                            float(chk.max_value) if chk.max_value is not None else None,
                        ]
                if col.comment:
                    entry["note"] = col.comment
                columns.append(entry)

            table_entry: dict[str, Any] = {"table": table.name, "columns": columns}
            if table.primary_key and len(table.primary_key) > 1:
                table_entry["composite_pk"] = table.primary_key
            if table.unique_constraints:
                table_entry["unique_groups"] = table.unique_constraints
            payload.append(table_entry)

        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    # ------------------------------------------------------------ Rendering --

    def render_create_tables(
        self, schema_name: str | None = None, *, include_constraints: bool = True
    ) -> str:
        """CREATE TABLE statements only — no foreign keys.

        FKs are emitted separately so this output is order-independent and works
        for cyclic schemas.

        With ``include_constraints=False`` the tables carry only their column
        definitions. The loader uses that form so it can bulk-COPY first and add
        every constraint afterwards, which is both faster and a stronger proof:
        the database validates the finished data rather than each row in turn.
        """
        return "\n\n".join(
            self._render_table(t, schema_name, include_constraints=include_constraints)
            for t in self.tables
        )

    def render_table_constraints(self, schema_name: str | None = None) -> list[str]:
        """PRIMARY KEY, UNIQUE and CHECK constraints as separate ALTER statements.

        The counterpart to ``render_create_tables(include_constraints=False)``.
        Returned as a list so a loader can apply them one at a time and report
        precisely which constraint a dataset failed.
        """
        statements: list[str] = []

        for table in self.tables:
            qualified = self._qualified(table.name, schema_name)

            if table.primary_key:
                columns = ", ".join(quote_ident(c) for c in table.primary_key)
                statements.append(
                    f"ALTER TABLE {qualified} ADD CONSTRAINT "
                    f"{quote_ident(f'pk_{table.name}')} PRIMARY KEY ({columns});"
                )

            for index, group in enumerate(table.unique_constraints):
                columns = ", ".join(quote_ident(c) for c in group)
                label = f"uq_{table.name}_{'_'.join(group)}"[:60] or f"uq_{table.name}_{index}"
                statements.append(
                    f"ALTER TABLE {qualified} ADD CONSTRAINT "
                    f"{quote_ident(label)} UNIQUE ({columns});"
                )

            for column in table.columns:
                if column.is_unique and not column.is_primary_key:
                    label = f"uq_{table.name}_{column.name}"[:60]
                    statements.append(
                        f"ALTER TABLE {qualified} ADD CONSTRAINT "
                        f"{quote_ident(label)} UNIQUE ({quote_ident(column.name)});"
                    )

            for check_index, statement in enumerate(self._check_clauses(table), start=1):
                label = f"ck_{table.name}_{check_index}"
                statements.append(
                    f"ALTER TABLE {qualified} ADD CONSTRAINT "
                    f"{quote_ident(label)} CHECK ({statement});"
                )

        return statements

    @staticmethod
    def _check_clauses(table: Table) -> list[str]:
        """Every CHECK expression a table should carry, enum domains included."""
        clauses: list[str] = []
        for column in table.columns:
            if column.type.allowed_values:
                values = ", ".join(quote_literal(v) for v in column.type.allowed_values)
                clauses.append(f"{quote_ident(column.name)} IN ({values})")
            clauses.extend(check.raw_sql for check in column.checks)
        clauses.extend(check.raw_sql for check in table.checks)
        return clauses

    def render_foreign_keys(self, schema_name: str | None = None) -> str:
        """ALTER TABLE ... ADD CONSTRAINT statements for every foreign key."""
        statements: list[str] = []
        for table in self.tables:
            for fk in table.foreign_keys:
                local = ", ".join(quote_ident(c) for c in fk.columns)
                referenced = ", ".join(quote_ident(c) for c in fk.ref_columns)
                clauses = [
                    f"ALTER TABLE {self._qualified(table.name, schema_name)}",
                    f"  ADD CONSTRAINT {quote_ident(fk.constraint_name(table.name))}",
                    f"  FOREIGN KEY ({local})"
                    f" REFERENCES {self._qualified(fk.ref_table, schema_name)} ({referenced})",
                ]
                if fk.on_delete:
                    clauses.append(f"  ON DELETE {fk.on_delete}")
                if fk.on_update:
                    clauses.append(f"  ON UPDATE {fk.on_update}")
                statements.append("\n".join(clauses) + ";")
        return "\n\n".join(statements)

    def render_postgres_ddl(self, schema_name: str | None = None) -> str:
        """Complete, executable PostgreSQL DDL for this schema."""
        parts: list[str] = []
        if schema_name:
            parts.append(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(schema_name)};\n")
        parts.append(self.render_create_tables(schema_name))
        foreign_keys = self.render_foreign_keys(schema_name)
        if foreign_keys:
            parts.append("\n" + foreign_keys)
        return "\n".join(parts).strip() + "\n"

    # ------------------------------------------------------------- internals --

    @staticmethod
    def _qualified(table: str, schema_name: str | None) -> str:
        if schema_name:
            return f"{quote_ident(schema_name)}.{quote_ident(table)}"
        return quote_ident(table)

    def _render_table(
        self, table: Table, schema_name: str | None, *, include_constraints: bool = True
    ) -> str:
        lines: list[str] = [f"CREATE TABLE {self._qualified(table.name, schema_name)} ("]
        body: list[str] = [f"  {col.render_pg()}" for col in table.columns]

        if not include_constraints:
            lines.append(",\n".join(body))
            lines.append(");")
            return "\n".join(lines)

        if table.primary_key:
            cols = ", ".join(quote_ident(c) for c in table.primary_key)
            body.append(f"  CONSTRAINT {quote_ident(f'pk_{table.name}')} PRIMARY KEY ({cols})")

        for index, group in enumerate(table.unique_constraints):
            cols = ", ".join(quote_ident(c) for c in group)
            label = f"uq_{table.name}_{'_'.join(group)}"[:60] or f"uq_{table.name}_{index}"
            body.append(f"  CONSTRAINT {quote_ident(label)} UNIQUE ({cols})")

        # Column-level CHECKs, then table-level ones. Enum domains become IN lists.
        check_index = 0
        for col in table.columns:
            if col.type.allowed_values:
                values = ", ".join(quote_literal(v) for v in col.type.allowed_values)
                label = f"ck_{table.name}_{col.name}_enum"[:60]
                body.append(
                    f"  CONSTRAINT {quote_ident(label)} "
                    f"CHECK ({quote_ident(col.name)} IN ({values}))"
                )
            for chk in col.checks:
                check_index += 1
                label = f"ck_{table.name}_{check_index}"
                body.append(f"  CONSTRAINT {quote_ident(label)} CHECK ({chk.raw_sql})")
        for chk in table.checks:
            check_index += 1
            label = f"ck_{table.name}_{check_index}"
            body.append(f"  CONSTRAINT {quote_ident(label)} CHECK ({chk.raw_sql})")

        lines.append(",\n".join(body))
        lines.append(");")
        return "\n".join(lines)
