"""A generation planner that uses no LLM at all.

This is deliberately a first-class component rather than a fallback afterthought,
because it does three jobs at once:

1. **Offline mode.** If Vertex credentials are missing or the API is down mid-demo,
   the whole Phase-1 flow still works. The data is less semantically rich, but it
   is structurally correct and relationally valid.
2. **Deterministic repair.** When Gemini's plan is wrong about one column, the
   reconciler patches *that column* from here instead of re-prompting for a whole
   new plan. Cheaper, faster, and far more predictable.
3. **Test fixtures.** Every generator test can build a real plan without a
   network call.

Inference is by column name first, then SQL type, then table-name context. It is
intentionally simple and readable — its job is to be *valid*, not optimal. Gemini
does the interesting semantic work; this keeps the floor from falling out.
"""

from __future__ import annotations

import re
from datetime import date

from app.models.plan import (
    AggregateKind,
    AggregateRule,
    ColumnGenerationPlan,
    ColumnRelationRule,
    DistributionKind,
    GenerationPlan,
    NumericDistribution,
    RelationRuleKind,
    SemanticType,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import BaseType, CheckKind, Column, SchemaModel, Table

#: Ordered name rules. First match wins, so put specific patterns before generic
#: ones (``contact_email`` before ``email``, ``birth_date`` before ``date``).
_NAME_RULES: list[tuple[str, SemanticType]] = [
    # people
    (r"^(first_?name|given_?name|fname)$", SemanticType.PERSON_FIRST_NAME),
    (r"^(last_?name|surname|family_?name|lname)$", SemanticType.PERSON_LAST_NAME),
    (r"^middle_?name$", SemanticType.PERSON_FIRST_NAME),
    (r"^(full_?name|person_?name|customer_?name|member_?name)$", SemanticType.PERSON_FULL_NAME),
    (r"e?mail", SemanticType.EMAIL),
    (r"(phone|mobile|telephone|fax)", SemanticType.PHONE),
    (r"^(username|login|handle)$", SemanticType.USERNAME),
    (r"^(gender|sex)$", SemanticType.GENDER),
    # places
    (r"(street|address)", SemanticType.STREET_ADDRESS),
    (r"^(city|town|municipality)$", SemanticType.CITY),
    (r"^(state|province|region)$", SemanticType.STATE),
    (r"^(country|nationality)$", SemanticType.COUNTRY),
    (r"(zip|postal)", SemanticType.POSTAL_CODE),
    # organisations
    (r"^(job_?title|position|role|designation)$", SemanticType.JOB_TITLE),
    (r"^industry$", SemanticType.INDUSTRY),
    (r"(website|url|homepage|link)", SemanticType.URL),
    (r"^(department|dept)(_name)?$", SemanticType.DEPARTMENT_NAME),
    # money and measures
    (r"(salary|wage|compensation|pay_?rate|income)", SemanticType.SALARY),
    (r"(price|cost|fee|fare|rate)$", SemanticType.PRICE),
    (r"(amount|total|subtotal|budget|balance|revenue|fine|coverage)", SemanticType.AMOUNT),
    (r"(percent|percentage|ratio|discount)", SemanticType.PERCENTAGE),
    (r"^(rating|score|stars)$", SemanticType.RATING),
    (r"(hours_?worked|duration|hours)$", SemanticType.DURATION_HOURS),
    (r"(number_of_pages|page_?count|pages)$", SemanticType.PAGE_COUNT),
    (r"(quantity|qty|count|stock|seats?|number_of_)", SemanticType.QUANTITY),
    # time
    (r"(birth_?date|date_?of_?birth|dob)", SemanticType.BIRTH_DATE),
    (r"(opening_?hours|business_?hours|hours_of_operation)", SemanticType.TIME_RANGE_TEXT),
    # Endings that have already happened, even though they close something out.
    (r"(death_?date|termination|return_?date)", SemanticType.PAST_DATE),
    (r"(due_?date|end_?date|expiry|expires)", SemanticType.FUTURE_DATE),
    (r"(created_?at|updated_?at|_?timestamp$|registration_?date|order_?date)",
     SemanticType.RECENT_TIMESTAMP),
    (r"(_date$|^date_|_on$|_at$)", SemanticType.PAST_DATE),
    # text
    (r"(description|biography|summary|comments?|notes?|instructions|goals|review_?text)",
     SemanticType.DESCRIPTION),
    (r"^(genre|category)$", SemanticType.GENRE),
    (r"^language$", SemanticType.LANGUAGE),
    (r"(item_?name|product_?name|dish|menu_?item)", SemanticType.PRODUCT_NAME),
    (r"^(title|book_?title)$", SemanticType.TITLE),
    # identifiers
    (r"^isbn$", SemanticType.ISBN),
    (r"(license|licence|registration_?number|plate)", SemanticType.LICENSE_NUMBER),
    (r"(_code$|^code$|sku)", SemanticType.CODE),
]

#: Columns that are genuinely absent for most rows. A dataset where every
#: employee has a termination date, or every author has died, reads as fake.
_SPARSE_NAMES = re.compile(
    r"(middle_?name|death_?date|termination|return_?date|end_?date|"
    r"cancelled|closed|deleted|resolved)",
    re.I,
)

#: Column pairs that must appear in chronological order within a row.
_ORDER_PAIRS: list[tuple[str, str]] = [
    ("start_date", "end_date"),
    ("loan_date", "due_date"),
    ("loan_date", "return_date"),
    ("birth_date", "death_date"),
    ("date_of_birth", "death_date"),
    ("hire_date", "termination_date"),
    ("join_date", "termination_date"),
    ("order_date", "delivery_date"),
    ("created_at", "updated_at"),
    ("publication_date", "acquired_date"),
]

#: Table-name context for an otherwise ambiguous ``name`` column.
_ORGANISATION_TABLES = re.compile(
    r"(compan|publisher|restaurant|branch|vendor|supplier|store|library|organi)", re.I
)
_PROJECT_TABLES = re.compile(r"(project|campaign|initiative|course|event)", re.I)
_DEPARTMENT_TABLES = re.compile(r"(department|team|division|unit)", re.I)

#: Semantic types whose values are numeric.
_NUMERIC_SEMANTICS = {
    SemanticType.SALARY,
    SemanticType.PRICE,
    SemanticType.AMOUNT,
    SemanticType.PERCENTAGE,
    SemanticType.QUANTITY,
    SemanticType.RATING,
    SemanticType.DURATION_HOURS,
    SemanticType.PAGE_COUNT,
}

#: Semantic types whose values are dates or timestamps.
_TEMPORAL_SEMANTICS = {
    SemanticType.PAST_DATE,
    SemanticType.FUTURE_DATE,
    SemanticType.BIRTH_DATE,
    SemanticType.RECENT_TIMESTAMP,
}

#: Default numeric ranges per semantic type, used when the schema says nothing.
_NUMERIC_DEFAULTS: dict[SemanticType, tuple[float, float, DistributionKind]] = {
    SemanticType.SALARY: (40_000, 180_000, DistributionKind.LOGNORMAL),
    SemanticType.PRICE: (5, 250, DistributionKind.LOGNORMAL),
    SemanticType.AMOUNT: (10, 5_000, DistributionKind.LOGNORMAL),
    SemanticType.PERCENTAGE: (0, 100, DistributionKind.UNIFORM),
    SemanticType.QUANTITY: (1, 50, DistributionKind.EXPONENTIAL),
    SemanticType.RATING: (1, 5, DistributionKind.NORMAL),
    SemanticType.DURATION_HOURS: (1, 400, DistributionKind.LOGNORMAL),
    SemanticType.PAGE_COUNT: (80, 900, DistributionKind.NORMAL),
}

_TODAY = date(2025, 1, 1)  # fixed reference so plans are reproducible


def infer_semantic_type(column: Column, table: Table) -> SemanticType:
    """Best-effort meaning for a column, from its name, type, and table."""
    name = column.name.lower()

    # Structural facts always win over naming.
    #
    # Foreign keys are checked before primary keys: a column can be both (the
    # parent half of a junction table's composite key), and in that case its
    # values must come from the parent, not from a counter.
    if table.foreign_key_for(column.name):
        return SemanticType.FOREIGN_KEY
    if column.is_primary_key:
        if column.type.base is BaseType.UUID:
            return SemanticType.UUID_VALUE
        if column.type.base.is_integer:
            return SemanticType.PRIMARY_KEY
        # A textual key such as a product code: fall through to name-based
        # inference so it gets a sensible generator. Uniqueness is enforced
        # separately, so it does not need a counter strategy.
    if column.allowed_values:
        return SemanticType.CATEGORICAL
    if column.type.base is BaseType.BOOLEAN:
        return SemanticType.BOOLEAN_FLAG

    for pattern, semantic in _NAME_RULES:
        if re.search(pattern, name):
            # A name rule must not contradict the column's storage type.
            if semantic in _TEMPORAL_SEMANTICS and not column.type.base.is_temporal:
                continue
            if semantic in _NUMERIC_SEMANTICS and not column.type.base.is_numeric:
                continue
            return semantic

    # An unqualified `name` depends on what the table is about.
    if name in {"name", "title"}:
        if _ORGANISATION_TABLES.search(table.name):
            return SemanticType.COMPANY_NAME
        if _DEPARTMENT_TABLES.search(table.name):
            return SemanticType.DEPARTMENT_NAME
        if _PROJECT_TABLES.search(table.name):
            return SemanticType.TITLE
        return SemanticType.TITLE

    # Fall back on the storage type.
    if column.type.base is BaseType.UUID:
        return SemanticType.UUID_VALUE
    if column.type.base.is_temporal:
        return SemanticType.PAST_DATE
    if column.type.base.is_numeric:
        return SemanticType.QUANTITY
    if column.type.base is BaseType.TEXT:
        return SemanticType.PARAGRAPH
    return SemanticType.SHORT_TEXT


def default_strategy(semantic: SemanticType, column: Column) -> Strategy:
    """The generation strategy implied by a semantic type and a SQL type."""
    if semantic is SemanticType.PRIMARY_KEY:
        return Strategy.SEQUENTIAL
    if semantic is SemanticType.UUID_VALUE:
        return Strategy.FAKER
    if semantic is SemanticType.FOREIGN_KEY:
        return Strategy.FOREIGN_KEY
    if semantic is SemanticType.CATEGORICAL or column.allowed_values:
        return Strategy.CATEGORICAL
    if semantic is SemanticType.BOOLEAN_FLAG:
        return Strategy.BOOLEAN
    if semantic in _NUMERIC_SEMANTICS:
        return Strategy.NUMERIC_DISTRIBUTION
    if semantic in _TEMPORAL_SEMANTICS:
        return Strategy.DATE_RANGE
    if semantic in {SemanticType.ISBN, SemanticType.LICENSE_NUMBER, SemanticType.CODE}:
        return Strategy.PATTERN
    return Strategy.FAKER


def _numeric_plan(semantic: SemanticType, column: Column) -> NumericDistribution:
    """Bounds for a numeric column, narrowed by CHECK constraints and the type."""
    low, high, kind = _NUMERIC_DEFAULTS.get(
        semantic, (0.0, 1_000.0, DistributionKind.UNIFORM)
    )

    # A CHECK constraint is authoritative over any default.
    for check in column.checks:
        if check.kind in (CheckKind.RANGE, CheckKind.COMPARISON):
            if check.min_value is not None:
                low = float(check.min_value)
            if check.max_value is not None:
                high = float(check.max_value)

    # The physical type is the outer limit.
    bounds = column.type.value_bounds()
    if bounds is not None:
        type_low, type_high = float(bounds[0]), float(bounds[1])
        low = max(low, max(type_low, 0.0) if low >= 0 else type_low)
        high = min(high, type_high)
    if high < low:
        high = low

    decimals = column.type.scale if column.type.base is BaseType.NUMERIC else 0
    if column.type.base.is_integer:
        decimals = 0

    return NumericDistribution(
        kind=kind,
        minimum=low,
        maximum=high,
        decimals=decimals,
    )


def _date_bounds(semantic: SemanticType) -> tuple[str, str]:
    match semantic:
        case SemanticType.BIRTH_DATE:
            return "1955-01-01", "2005-12-31"
        case SemanticType.FUTURE_DATE:
            return _TODAY.isoformat(), "2027-12-31"
        case SemanticType.RECENT_TIMESTAMP:
            return "2023-01-01", _TODAY.isoformat()
        case _:
            return "2015-01-01", _TODAY.isoformat()


def _pattern_for(semantic: SemanticType, column: Column) -> str | None:
    match semantic:
        case SemanticType.ISBN:
            return "978-#-###-#####-#"
        case SemanticType.LICENSE_NUMBER:
            return "??-####-??"
        case SemanticType.CODE:
            width = min(column.type.max_text_length() or 8, 8)
            return "#" * max(width, 3)
        case _:
            return None


def plan_column(column: Column, table: Table) -> ColumnGenerationPlan:
    """Build a plan for one column with no LLM involvement."""
    semantic = infer_semantic_type(column, table)
    strategy = default_strategy(semantic, column)

    plan = ColumnGenerationPlan(
        column=column.name,
        semantic_type=semantic,
        strategy=strategy,
        description=f"{semantic.value.replace('_', ' ').lower()} inferred from the schema",
        unique=column.is_unique or column.is_primary_key,
        nullable_probability=0.0,
    )

    if strategy is Strategy.CATEGORICAL:
        plan.allowed_values = list(column.allowed_values or [])
    elif strategy is Strategy.NUMERIC_DISTRIBUTION:
        plan.numeric = _numeric_plan(semantic, column)
    elif strategy is Strategy.DATE_RANGE:
        plan.date_min, plan.date_max = _date_bounds(semantic)
    elif strategy is Strategy.PATTERN:
        plan.pattern = _pattern_for(semantic, column)

    # Optional columns get some genuine sparsity, so NULL handling is exercised.
    # Keys are never sparse; a nullable foreign key that was deferred to break a
    # cycle is filled by a later pass, so it is left alone here too.
    if column.nullable and semantic not in {
        SemanticType.PRIMARY_KEY,
        SemanticType.FOREIGN_KEY,
        SemanticType.UUID_VALUE,
    }:
        plan.nullable_probability = 0.85 if _SPARSE_NAMES.search(column.name) else 0.1

    return plan


def infer_relation_rules(table: Table) -> list[ColumnRelationRule]:
    """Intra-row rules that can be read straight off the schema.

    Only three shapes, all safe to infer without domain knowledge. Gemini adds
    the interesting ones; these keep offline output from being obviously wrong.
    """
    rules: list[ColumnRelationRule] = []
    names = set(table.column_names)

    # 1. Chronological column pairs.
    for earlier, later in _ORDER_PAIRS:
        if earlier in names and later in names:
            rules.append(
                ColumnRelationRule(
                    kind=RelationRuleKind.ORDER,
                    columns=[earlier, later],
                    description=f"{later} must not precede {earlier}",
                )
            )

    # 2. `available_x` can never exceed `x`.
    for column_name in table.column_names:
        match = re.match(r"^available_(.+)$", column_name)
        if match and match.group(1) in names:
            rules.append(
                ColumnRelationRule(
                    kind=RelationRuleKind.LESS_OR_EQUAL,
                    columns=[column_name, match.group(1)],
                    description=f"{column_name} cannot exceed {match.group(1)}",
                )
            )

    # 3. Two foreign keys into the same parent should not point at the same row —
    #    nobody reviews themselves.
    by_parent: dict[str, list[str]] = {}
    for foreign_key in table.foreign_keys:
        if len(foreign_key.columns) == 1:
            by_parent.setdefault(foreign_key.ref_table, []).append(foreign_key.columns[0])
    for parent, columns in by_parent.items():
        if len(columns) == 2:
            rules.append(
                ColumnRelationRule(
                    kind=RelationRuleKind.NOT_EQUAL,
                    columns=sorted(columns),
                    description=f"both reference {parent}; they must differ",
                )
            )

    return rules


#: Column names that hold a line-item total, and the per-unit price columns they
#: are computed from.
_LINE_TOTAL_NAMES = ("subtotal", "line_total", "item_total", "extended_price")
_UNIT_PRICE_NAMES = ("price", "unit_price", "amount", "cost", "rate")
_QUANTITY_NAMES = ("quantity", "qty", "units")

#: Parent columns that roll up their children's line totals.
_ROLLUP_NAMES = ("total_amount", "total", "order_total", "grand_total", "total_price")


def infer_derived_rules(table: Table, schema: SchemaModel) -> list[ColumnRelationRule]:
    """Spot line-item totals that should be computed rather than invented.

    ``Order_Items.subtotal`` is not an independent random number: it is
    ``quantity`` times the price of the menu item the row points at. Generating
    it independently produces a dataset whose arithmetic does not add up, which
    is exactly what someone checks first.
    """
    rules: list[ColumnRelationRule] = []
    names = {c.name for c in table.columns}

    target = next((n for n in _LINE_TOTAL_NAMES if n in names), None)
    quantity = next((n for n in _QUANTITY_NAMES if n in names), None)
    if target is None or quantity is None:
        return rules

    for foreign_key in table.foreign_keys:
        parent = schema.table(foreign_key.ref_table)
        if parent is None or parent.name == table.name:
            continue
        price = next(
            (
                n
                for n in _UNIT_PRICE_NAMES
                if (column := parent.column(n)) is not None and column.type.base.is_numeric
            ),
            None,
        )
        if price is None:
            continue
        rules.append(
            ColumnRelationRule(
                kind=RelationRuleKind.DERIVED,
                columns=[target],
                expression=f"{quantity} * {parent.name}.{price}",
                description=f"{target} = {quantity} x {parent.name}.{price}",
            )
        )
        break

    return rules


def infer_aggregate_rules(table: Table, schema: SchemaModel) -> list[AggregateRule]:
    """Spot parent totals that should be the sum of their children's line totals."""
    names = {c.name for c in table.columns}
    target = next((n for n in _ROLLUP_NAMES if n in names), None)
    if target is None or not table.primary_key:
        return []

    column = table.column(target)
    if column is None or not column.type.base.is_numeric:
        return []

    for child in schema.tables:
        if child.name == table.name:
            continue
        foreign_key = next(
            (fk for fk in child.foreign_keys if fk.ref_table == table.name), None
        )
        if foreign_key is None:
            continue
        child_names = {c.name for c in child.columns}
        value_column = next((n for n in _LINE_TOTAL_NAMES if n in child_names), None)
        if value_column is None:
            continue
        return [
            AggregateRule(
                target_column=target,
                child_table=child.name,
                child_foreign_key_column=foreign_key.columns[0],
                child_value_column=value_column,
                aggregate=AggregateKind.SUM,
            )
        ]

    return []


def _row_count_for(table: Table, schema: SchemaModel, base_rows: int) -> tuple[int, str]:
    """A defensible, if unambitious, table size.

    Gemini proposes far better ratios from domain understanding. This only needs
    to avoid the obviously silly case of a thousand companies employing a
    thousand people between them.
    """
    outgoing = len(table.foreign_keys)
    referenced_by = sum(
        1
        for other in schema.tables
        for fk in other.foreign_keys
        if fk.ref_table == table.name and other.name != table.name
    )

    if outgoing == 0 and referenced_by >= 2:
        count = max(10, base_rows // 20)
        return count, "root lookup table referenced by several others, so kept small"
    if referenced_by >= 2:
        count = max(10, base_rows // 4)
        return count, "referenced by several tables, so smaller than its children"
    if outgoing == 0 and referenced_by == 1:
        count = max(10, base_rows // 4)
        return count, "parent table, smaller than the rows referencing it"
    if outgoing >= 2 and referenced_by == 0:
        return base_rows * 2, "junction table, larger than either parent"
    return base_rows, "standard fact table at the requested base size"


def plan_table(table: Table, schema: SchemaModel, base_rows: int) -> TableGenerationPlan:
    row_count, rationale = _row_count_for(table, schema, base_rows)
    return TableGenerationPlan(
        table=table.name,
        row_count=row_count,
        row_count_rationale=rationale,
        columns=[plan_column(column, table) for column in table.columns],
        relation_rules=infer_relation_rules(table) + infer_derived_rules(table, schema),
        aggregate_rules=infer_aggregate_rules(table, schema),
    )


def build_heuristic_plan(schema: SchemaModel, base_rows: int = 1000) -> GenerationPlan:
    """Produce a complete, valid generation plan without contacting any model."""
    return GenerationPlan(
        dataset_description=(
            f"Synthetic dataset generated from a {len(schema.tables)}-table schema "
            f"without model assistance."
        ),
        domain="generic",
        global_notes=None,
        tables=[plan_table(table, schema, base_rows) for table in schema.tables],
    )
