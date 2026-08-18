"""DDL parser: SQL text in, ``SchemaModel`` out.

Parsing runs in four passes, and the ordering matters for the sample schemas:

1. **CREATE TYPE** — register any ``CREATE TYPE x AS ENUM (...)`` domains so
   columns declared with that type resolve later.
2. **CREATE TABLE** — build tables, columns, and inline constraints. Foreign-key
   *targets* are recorded but not resolved.
3. **ALTER TABLE** — apply late constraints. ``library_mgm_schema.ddl`` adds a
   foreign key this way, and a single-pass parser would drop it silently.
4. **Resolve** — bind every foreign key to its target table and, where the DDL
   omitted the referenced column list, to the target's primary key.

Splitting resolution into pass 4 is what makes forward references work:
``Employees`` references ``Departments`` fifteen lines before ``Departments``
exists in the same file.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from app.ddlparse.checks import parse_check_constraint
from app.ddlparse.normalize import (
    detect_dialect,
    enum_values,
    is_serial,
    normalize_type,
)
from app.errors import DdlParseError
from app.models.schema import (
    BaseType,
    CheckKind,
    Column,
    ForeignKey,
    SchemaModel,
    SqlType,
    Table,
)

#: Dialects attempted in order. PostgreSQL first because it is the target and,
#: in practice, sqlglot's PostgreSQL parser also accepts the MySQL constructs in
#: our fixtures. MySQL is the fallback for genuinely MySQL-only syntax.
_DIALECT_ATTEMPTS: tuple[str | None, ...] = ("postgres", "mysql", None)

#: Matches a trailing line comment so we can attach it to a column.
_TRAILING_COMMENT = re.compile(r"--\s*(?P<text>.+?)\s*$")


def _identifier_name(node: exp.Expression | None) -> str | None:
    """Best-effort name extraction from Identifier / Table / Column / Schema nodes."""
    if node is None:
        return None
    if isinstance(node, exp.Identifier):
        return node.name
    if isinstance(node, exp.Schema):
        return _identifier_name(node.this)
    if isinstance(node, exp.Table | exp.Column):
        return node.name
    name = getattr(node, "name", None)
    return name if isinstance(name, str) and name else None


def _column_names(nodes: list[exp.Expression] | None) -> list[str]:
    names: list[str] = []
    for node in nodes or []:
        name = _identifier_name(node)
        if name:
            names.append(name.lower())
    return names


def _parse_statements(sql: str) -> tuple[list[exp.Expression], str | None]:
    """Parse with the first dialect that succeeds; raise DdlParseError if none do."""
    last_error: ParseError | None = None
    for dialect in _DIALECT_ATTEMPTS:
        try:
            statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
        except ParseError as exc:
            last_error = exc
            continue
        if statements:
            return statements, dialect

    if last_error is not None:
        message = str(last_error).split("\n")[0]
        raise DdlParseError(
            "The file could not be parsed as SQL DDL.",
            detail=message,
        )
    raise DdlParseError(
        "No SQL statements were found in the file.",
        hint="The file appears to be empty or contains only comments.",
    )


def _collect_comments(sql: str) -> dict[str, str]:
    """Map ``table.column`` -> trailing ``--`` comment, scanned from raw text.

    sqlglot discards most trailing comments, but they carry real intent in these
    schemas — ``Departments.manager_id`` is annotated as a foreign key that is
    never actually declared as one. We surface the text to Gemini as a semantic
    hint while the parser continues to treat the column as a plain integer.
    """
    comments: dict[str, str] = {}
    current_table: str | None = None

    for line in sql.splitlines():
        create = re.match(r"\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"]?(\w+)", line, re.I)
        if create:
            current_table = create.group(1).lower()
            continue
        if current_table is None:
            continue
        if re.match(r"\s*\)\s*;?\s*$", line):
            current_table = None
            continue

        match = _TRAILING_COMMENT.search(line)
        if not match:
            continue
        before = line[: match.start()].strip()
        column = re.match(r"[`\"]?(\w+)[`\"]?\s", before)
        if column:
            comments[f"{current_table}.{column.group(1).lower()}"] = match.group("text")

    return comments


class _Parser:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.tables: list[Table] = []
        self.by_name: dict[str, Table] = {}
        self.warnings: list[str] = []
        #: name -> members, from CREATE TYPE ... AS ENUM
        self.enum_types: dict[str, list[str]] = {}
        self.comments = _collect_comments(sql)

    # ------------------------------------------------------------ pass 1-2 --

    def _resolve_user_type(self, column_type: SqlType, data_type: exp.DataType | None) -> SqlType:
        """Substitute a registered CREATE TYPE enum for a user-defined type."""
        if data_type is None or not self.enum_types:
            return column_type
        # A USERDEFINED type carries its name in `kind`, not in `this`.
        if data_type.this is exp.DataType.Type.USERDEFINED:
            raw_name = _identifier_name(data_type.args.get("kind"))
        else:
            raw_name = _identifier_name(data_type.this)
        type_name = (raw_name or data_type.sql()).lower()
        members = self.enum_types.get(type_name)
        if not members:
            return column_type
        return SqlType(
            base=BaseType.VARCHAR,
            length=max((len(m) for m in members), default=32),
            allowed_values=members,
            source_type=type_name,
        )

    def _build_column(
        self, node: exp.ColumnDef, table_name: str
    ) -> tuple[Column, list[ForeignKey]]:
        """Build a column, plus any foreign key declared inline via REFERENCES."""
        name = node.name
        data_type = node.args.get("kind")
        column_type = normalize_type(data_type)
        column_type = self._resolve_user_type(column_type, data_type)

        column = Column(
            name=name.lower(),
            original_name=name,
            type=column_type,
            nullable=True,
            is_identity=is_serial(data_type),
            comment=self.comments.get(f"{table_name}.{name.lower()}"),
        )
        inline_fks: list[ForeignKey] = []

        for wrapper in node.args.get("constraints") or []:
            kind = wrapper.kind if isinstance(wrapper, exp.ColumnConstraint) else wrapper
            self._apply_column_constraint(column, kind, table_name, inline_fks)

        # A primary key is implicitly NOT NULL in every supported dialect.
        if column.is_primary_key:
            column.nullable = False
        return column, inline_fks

    def _apply_column_constraint(
        self,
        column: Column,
        kind: exp.Expression,
        table_name: str,
        inline_fks: list[ForeignKey],
    ) -> None:
        match kind:
            case exp.PrimaryKeyColumnConstraint():
                column.is_primary_key = True
                column.nullable = False

            case exp.NotNullColumnConstraint():
                # sqlglot represents an explicit `NULL` as NotNull(allow_null=True).
                column.nullable = bool(kind.args.get("allow_null"))

            case exp.UniqueColumnConstraint():
                column.is_unique = True

            case exp.AutoIncrementColumnConstraint() | exp.GeneratedAsIdentityColumnConstraint():
                column.is_identity = True

            case exp.DefaultColumnConstraint():
                inner = kind.this
                if inner is not None:
                    column.default = inner.sql(dialect="postgres")

            case exp.CheckColumnConstraint():
                predicate = parse_check_constraint(kind.this, default_column=column.name)
                column.checks.append(predicate)
                if predicate.kind is CheckKind.UNSUPPORTED:
                    self.warnings.append(
                        f"{table_name}.{column.name}: CHECK constraint is preserved in the "
                        f"generated schema but not used to guide generation "
                        f"({predicate.raw_sql})."
                    )

            case exp.Reference():
                # Inline `col UUID REFERENCES parent(col)` — a table-level foreign
                # key written on the column.
                foreign_key = self._foreign_key_from_reference([column.name], kind)
                if foreign_key:
                    inline_fks.append(foreign_key)

            case exp.CommentColumnConstraint():
                inner = kind.this
                if isinstance(inner, exp.Literal):
                    column.comment = inner.name

            case exp.ComputedColumnConstraint():
                self.warnings.append(
                    f"{table_name}.{column.name}: generated/computed columns are not "
                    f"populated by the data generator."
                )

            case _:
                return

    def _build_table(self, statement: exp.Create) -> None:
        schema = statement.this
        if not isinstance(schema, exp.Schema):
            # e.g. CREATE TABLE x AS SELECT ... — no column definitions to read.
            name = _identifier_name(statement.this) or "<unknown>"
            self.warnings.append(f"Skipped '{name}': no column definitions found.")
            return

        raw_name = _identifier_name(schema.this) or "<unknown>"
        name = raw_name.lower()
        if name in self.by_name:
            self.warnings.append(f"Duplicate definition of table '{raw_name}' was ignored.")
            return

        table = Table(name=name, original_name=raw_name)

        for element in schema.expressions:
            if isinstance(element, exp.ColumnDef):
                column, inline_fks = self._build_column(element, name)
                table.columns.append(column)
                table.foreign_keys.extend(inline_fks)
            else:
                self._apply_table_constraint(table, element)

        # Inline `col INT PRIMARY KEY` participates in the table's primary key.
        if not table.primary_key:
            table.primary_key = [c.name for c in table.columns if c.is_primary_key]
        else:
            for column_name in table.primary_key:
                column = table.column(column_name)
                if column:
                    column.is_primary_key = True
                    column.nullable = False

        if not table.primary_key:
            self.warnings.append(
                f"Table '{raw_name}' has no primary key; generated rows will not be "
                f"uniquely addressable."
            )

        self.tables.append(table)
        self.by_name[name] = table

    def _apply_table_constraint(self, table: Table, element: exp.Expression) -> None:
        match element:
            case exp.PrimaryKey():
                table.primary_key = _column_names(element.expressions)

            case exp.ForeignKey():
                foreign_key = self._build_foreign_key(element)
                if foreign_key:
                    table.foreign_keys.append(foreign_key)

            case exp.UniqueColumnConstraint():
                columns = _column_names(
                    element.this.expressions if isinstance(element.this, exp.Schema) else []
                )
                if columns:
                    table.unique_constraints.append(columns)

            case exp.CheckColumnConstraint():
                predicate = parse_check_constraint(element.this)
                table.checks.append(predicate)

            case exp.Constraint():
                # A named constraint wrapping one of the above.
                for inner in element.expressions:
                    self._apply_table_constraint(table, inner)
                name = _identifier_name(element.this)
                if name and table.foreign_keys and table.foreign_keys[-1].name is None:
                    table.foreign_keys[-1].name = name

            case _:
                return

    def _foreign_key_from_reference(
        self,
        local: list[str],
        reference: exp.Expression,
        *,
        extra_options: list[exp.Expression] | None = None,
    ) -> ForeignKey | None:
        """Build a ForeignKey from a REFERENCES clause, wherever it was written."""
        target = reference.this
        ref_table = _identifier_name(target)
        if not local or not ref_table:
            return None

        ref_columns: list[str] = []
        if isinstance(target, exp.Schema):
            ref_columns = _column_names(target.expressions)

        # ON DELETE / ON UPDATE hang off the Reference node, not the ForeignKey.
        on_delete: str | None = None
        on_update: str | None = None
        options = list(reference.args.get("options") or []) + list(extra_options or [])
        for option in options:
            upper = str(option).upper().strip()
            if upper.startswith("ON DELETE"):
                on_delete = upper.removeprefix("ON DELETE").strip()
            elif upper.startswith("ON UPDATE"):
                on_update = upper.removeprefix("ON UPDATE").strip()

        return ForeignKey(
            columns=local,
            ref_table=ref_table.lower(),
            ref_columns=ref_columns or list(local),
            on_delete=on_delete,
            on_update=on_update,
        )

    def _build_foreign_key(self, node: exp.ForeignKey) -> ForeignKey | None:
        reference = node.args.get("reference")
        if reference is None:
            return None
        return self._foreign_key_from_reference(
            _column_names(node.expressions),
            reference,
            extra_options=node.args.get("options"),
        )

    def _build_enum_type(self, statement: exp.Create) -> None:
        """Register ``CREATE TYPE name AS ENUM ('a', 'b')``."""
        name = _identifier_name(statement.this)
        if not name:
            return
        members: list[str] = []
        for node in statement.walk():
            if isinstance(node, exp.DataType) and node.this is exp.DataType.Type.ENUM:
                members = enum_values(node)
                break
        if not members:
            members = [
                literal.name for literal in statement.find_all(exp.Literal) if literal.is_string
            ]
        if members:
            self.enum_types[name.lower()] = members

    # -------------------------------------------------------------- pass 3 --

    def _apply_alter(self, statement: exp.Alter) -> None:
        table_name = _identifier_name(statement.this)
        if not table_name:
            return
        table = self.by_name.get(table_name.lower())
        if table is None:
            self.warnings.append(
                f"ALTER TABLE refers to unknown table '{table_name}'; the statement was ignored."
            )
            return

        for action in statement.args.get("actions") or []:
            if not isinstance(action, exp.AddConstraint):
                continue
            for element in action.expressions:
                before = len(table.foreign_keys)
                self._apply_table_constraint(table, element)
                for foreign_key in table.foreign_keys[before:]:
                    foreign_key.from_alter = True

    # -------------------------------------------------------------- pass 4 --

    def _resolve_foreign_keys(self) -> None:
        for table in self.tables:
            resolved: list[ForeignKey] = []
            for foreign_key in table.foreign_keys:
                target = self.by_name.get(foreign_key.ref_table)
                if target is None:
                    self.warnings.append(
                        f"{table.name}: foreign key on "
                        f"({', '.join(foreign_key.columns)}) references unknown table "
                        f"'{foreign_key.ref_table}' and was dropped."
                    )
                    continue

                # `REFERENCES parent` with no column list means the parent's PK.
                omits_columns = (
                    not foreign_key.ref_columns
                    or foreign_key.ref_columns == foreign_key.columns
                )
                if omits_columns and target.primary_key:
                    foreign_key.ref_columns = list(target.primary_key)

                missing = [c for c in foreign_key.ref_columns if target.column(c) is None]
                if missing:
                    self.warnings.append(
                        f"{table.name}: foreign key references missing column(s) "
                        f"{', '.join(missing)} on '{target.name}' and was dropped."
                    )
                    continue

                local_missing = [c for c in foreign_key.columns if table.column(c) is None]
                if local_missing:
                    self.warnings.append(
                        f"{table.name}: foreign key names unknown local column(s) "
                        f"{', '.join(local_missing)} and was dropped."
                    )
                    continue

                resolved.append(foreign_key)
            table.foreign_keys = resolved

    def _promote_enum_checks(self) -> None:
        """Fold ``CHECK (col IN (...))`` into the column's allowed_values.

        Native PostgreSQL schemas express enums this way, and the generator should
        treat them identically to a MySQL inline ENUM.
        """
        for table in self.tables:
            for column in table.columns:
                if column.type.allowed_values:
                    continue
                for check in column.checks:
                    if check.kind is CheckKind.IN_LIST and check.values:
                        column.type.allowed_values = check.values
                        break

    # ---------------------------------------------------------------- run ---

    def run(self) -> SchemaModel:
        statements, _ = _parse_statements(self.sql)

        for statement in statements:
            if isinstance(statement, exp.Create) and (statement.kind or "").upper() == "TYPE":
                self._build_enum_type(statement)

        for statement in statements:
            if isinstance(statement, exp.Create) and (statement.kind or "").upper() == "TABLE":
                self._build_table(statement)

        for statement in statements:
            if isinstance(statement, exp.Alter):
                self._apply_alter(statement)

        if not self.tables:
            raise DdlParseError(
                "No CREATE TABLE statements were found in the file.",
                hint="Upload a schema file containing at least one CREATE TABLE statement.",
            )

        self._resolve_foreign_keys()
        self._promote_enum_checks()

        return SchemaModel(
            tables=self.tables,
            source_dialect=detect_dialect(statements),
            warnings=self.warnings,
        )


def parse_ddl(sql: str) -> SchemaModel:
    """Parse SQL DDL into the internal schema model.

    Raises:
        DdlParseError: the text is not parseable SQL, or contains no tables.
    """
    if not sql or not sql.strip():
        raise DdlParseError(
            "The uploaded file is empty.",
            hint="Upload a .sql, .ddl, or .txt file containing CREATE TABLE statements.",
        )
    return _Parser(sql).run()
