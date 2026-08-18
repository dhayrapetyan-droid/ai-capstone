"""The generation plan — Gemini's structured description of what data to create.

This is the central artifact of Phase 1 and the main use of Gemini structured
output. Gemini reads the *schema* and the user's *instructions* and returns a
plan; application code then executes it. The model never sees or produces rows.

The division of labour is strict:

* **Gemini decides** what a column *means* — that ``salary`` is money in a
  software-company range, that ``city`` should lean toward Yerevan and Berlin,
  that ``Companies`` needs far fewer rows than ``Employees``.
* **Code decides** everything about integrity — primary keys, foreign keys,
  uniqueness, NOT NULL, CHECK ranges, and row ordering. Anything in this plan
  that contradicts the schema is overridden by
  :mod:`app.generation.reconcile` before a single row is generated.

Schema-design constraints, because these models are converted to a Gemini
response schema:

* no ``dict`` fields — Gemini has no reliable free-form object support
* ``float``, never ``Decimal``
* dates as ISO-8601 strings, not ``date`` objects
* every optional field has a default, so the response schema's ``required``
  list stays short and the model has less to get wrong
* ``max_length`` on prose fields keeps responses brief, which matters: a
  nine-table schema is close to the output-token budget.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class SemanticType(StrEnum):
    """What a column *means*, independent of its SQL type.

    The generator maps these onto concrete value providers. Members marked
    "structural" are assigned by code from the schema and are not Gemini's to
    choose — the reconciler overwrites them if it disagrees.
    """

    # -- people
    PERSON_FIRST_NAME = "PERSON_FIRST_NAME"
    PERSON_LAST_NAME = "PERSON_LAST_NAME"
    PERSON_FULL_NAME = "PERSON_FULL_NAME"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    USERNAME = "USERNAME"
    GENDER = "GENDER"

    # -- places
    STREET_ADDRESS = "STREET_ADDRESS"
    CITY = "CITY"
    STATE = "STATE"
    COUNTRY = "COUNTRY"
    POSTAL_CODE = "POSTAL_CODE"

    # -- organisations
    COMPANY_NAME = "COMPANY_NAME"
    DEPARTMENT_NAME = "DEPARTMENT_NAME"
    JOB_TITLE = "JOB_TITLE"
    INDUSTRY = "INDUSTRY"
    URL = "URL"

    # -- money and measures
    SALARY = "SALARY"
    PRICE = "PRICE"
    AMOUNT = "AMOUNT"
    PERCENTAGE = "PERCENTAGE"
    QUANTITY = "QUANTITY"
    RATING = "RATING"
    DURATION_HOURS = "DURATION_HOURS"
    PAGE_COUNT = "PAGE_COUNT"

    # -- time
    PAST_DATE = "PAST_DATE"
    FUTURE_DATE = "FUTURE_DATE"
    BIRTH_DATE = "BIRTH_DATE"
    RECENT_TIMESTAMP = "RECENT_TIMESTAMP"
    TIME_RANGE_TEXT = "TIME_RANGE_TEXT"

    # -- text
    SHORT_TEXT = "SHORT_TEXT"
    PARAGRAPH = "PARAGRAPH"
    PRODUCT_NAME = "PRODUCT_NAME"
    TITLE = "TITLE"
    DESCRIPTION = "DESCRIPTION"
    GENRE = "GENRE"
    LANGUAGE = "LANGUAGE"

    # -- identifiers
    UUID_VALUE = "UUID_VALUE"
    SEQUENTIAL_ID = "SEQUENTIAL_ID"
    ISBN = "ISBN"
    LICENSE_NUMBER = "LICENSE_NUMBER"
    CODE = "CODE"

    # -- structural: assigned by code, not by Gemini
    PRIMARY_KEY = "PRIMARY_KEY"
    FOREIGN_KEY = "FOREIGN_KEY"
    CATEGORICAL = "CATEGORICAL"
    BOOLEAN_FLAG = "BOOLEAN_FLAG"
    DERIVED = "DERIVED"
    AGGREGATE = "AGGREGATE"


class Strategy(StrEnum):
    """How the generator should actually produce values for a column."""

    FAKER = "FAKER"  # provider registry lookup, keyed by semantic_type
    CATEGORICAL = "CATEGORICAL"  # weighted choice over allowed_values
    NUMERIC_DISTRIBUTION = "NUMERIC_DISTRIBUTION"
    DATE_RANGE = "DATE_RANGE"
    LLM_POOL = "LLM_POOL"  # sample from a Gemini-generated pool of values
    PATTERN = "PATTERN"  # format template, uniqueness-safe
    TEMPLATE = "TEMPLATE"  # composed from other columns in the same row
    SEQUENTIAL = "SEQUENTIAL"  # primary-key counter
    FOREIGN_KEY = "FOREIGN_KEY"  # sampled from the parent's key pool
    DERIVED = "DERIVED"  # expression over same-row columns
    CONSTANT = "CONSTANT"
    BOOLEAN = "BOOLEAN"


class DistributionKind(StrEnum):
    UNIFORM = "UNIFORM"
    NORMAL = "NORMAL"
    LOGNORMAL = "LOGNORMAL"
    EXPONENTIAL = "EXPONENTIAL"


class NumericDistribution(BaseModel):
    """Shape of a numeric column's values.

    Bounds here are *semantic* — what the data should look like. They are always
    intersected with the column's physical type bounds and CHECK constraints by
    the reconciler, which is what stops a ``NUMERIC(3,2)`` rating from exceeding
    5.0 even though the type permits 9.99.
    """

    kind: DistributionKind = DistributionKind.UNIFORM
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    stddev: float | None = None
    #: Digits after the decimal point. Defaults to the column's scale.
    decimals: int | None = None
    #: Fraction of values deliberately drawn outside the typical range.
    outlier_fraction: float = Field(0.0, ge=0.0, le=0.1)


class ColumnGenerationPlan(BaseModel):
    """How to generate one column."""

    column: str
    semantic_type: SemanticType
    strategy: Strategy
    #: One short sentence of rationale. Shown in the UI so the plan is
    #: explainable during a demo.
    description: str = Field("", max_length=200)

    # -- categorical
    allowed_values: list[str] = Field(default_factory=list)
    #: Relative weights aligned with ``allowed_values``. Empty means uniform.
    value_weights: list[float] = Field(default_factory=list)

    # -- numeric
    numeric: NumericDistribution | None = None

    # -- temporal (ISO-8601 dates, e.g. "1985-03-14")
    date_min: str | None = None
    date_max: str | None = None

    # -- textual
    #: Format template where ``#`` is a random digit, e.g. "978-#-###-#####-#".
    pattern: str | None = None
    #: Composed from other columns, e.g. "{first_name}.{last_name}@example.com".
    template: str | None = None
    #: Names a shared pool of Gemini-generated values (LLM_POOL strategy).
    pool_key: str | None = None
    pool_size: int = Field(150, ge=20, le=400)
    #: Faker locale hint drawn from the user's instructions, e.g. "hy_AM".
    locale_hint: str | None = None
    constant_value: str | None = None

    # -- constraints
    unique: bool = False
    nullable_probability: float = Field(0.0, ge=0.0, le=1.0)
    #: The slice of the user's instructions that motivated this column's plan.
    user_instruction: str | None = Field(None, max_length=300)

    @field_validator("date_min", "date_max")
    @classmethod
    def _valid_iso_date(cls, value: str | None) -> str | None:
        """Reject anything that is not an ISO date, rather than failing later."""
        if value in (None, ""):
            return None
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"expected an ISO-8601 date (YYYY-MM-DD), got {value!r}") from exc
        return value

    @property
    def parsed_date_min(self) -> date | None:
        return date.fromisoformat(self.date_min) if self.date_min else None

    @property
    def parsed_date_max(self) -> date | None:
        return date.fromisoformat(self.date_max) if self.date_max else None


class RelationRuleKind(StrEnum):
    """Intra-row consistency rules the generator enforces after filling a row."""

    ORDER = "ORDER"  # columns[0] <= columns[1], e.g. start_date <= end_date
    LESS_OR_EQUAL = "LESS_OR_EQUAL"  # numeric, e.g. available_quantity <= quantity
    NOT_EQUAL = "NOT_EQUAL"  # e.g. reviewer_id != employee_id
    CONDITIONAL_NULL = "CONDITIONAL_NULL"  # null unless condition column matches
    DERIVED = "DERIVED"  # computed from other columns


class ColumnRelationRule(BaseModel):
    """A relationship between columns of the same row.

    These carry most of the realism that a per-column plan cannot express: that a
    loan's ``return_date`` only exists once it has been returned, that
    ``available_quantity`` never exceeds ``quantity``, that an author's
    ``death_date`` follows their ``birth_date``.
    """

    kind: RelationRuleKind
    #: Columns involved, in the order the rule reads them.
    columns: list[str] = Field(min_length=1)
    #: For DERIVED: a restricted arithmetic expression over same-row columns,
    #: optionally dereferencing a parent through a foreign key, e.g.
    #: "quantity * menu.price".
    expression: str | None = None
    #: For CONDITIONAL_NULL: the column whose value gates nullability.
    condition_column: str | None = None
    #: Values of ``condition_column`` for which the target must be non-null.
    condition_values: list[str] = Field(default_factory=list)
    description: str = Field("", max_length=200)


class AggregateKind(StrEnum):
    SUM = "SUM"
    COUNT = "COUNT"
    AVG = "AVG"
    MIN = "MIN"
    MAX = "MAX"


class AggregateRule(BaseModel):
    """A parent column computed from its children, applied after all tables exist.

    ``Orders.total_amount`` is the sum of its ``Order_Items.subtotal`` — a
    dependency that runs *against* foreign-key insertion order, so it cannot be
    satisfied while generating the parent. The generator resolves these in a
    final pass, which is what makes analytical answers reconcile during a demo.
    """

    target_column: str
    child_table: str
    child_foreign_key_column: str
    child_value_column: str
    aggregate: AggregateKind = AggregateKind.SUM
    #: Value for parents with no children.
    default_when_empty: float = 0.0


class FanoutKind(StrEnum):
    UNIFORM = "UNIFORM"  # every parent equally likely
    ZIPF = "ZIPF"  # a few parents dominate — realistic for popularity
    NORMAL = "NORMAL"  # children cluster around an average per parent


class ForeignKeyDistribution(BaseModel):
    """How child rows spread across parent rows.

    Uniform is fine for bookkeeping links, but real data is lumpy: a handful of
    restaurants get most orders, a few authors most loans. ZIPF makes
    "top N by count" questions produce interesting answers.
    """

    columns: list[str] = Field(min_length=1)
    kind: FanoutKind = FanoutKind.UNIFORM
    #: Ensure every parent is referenced at least once where row counts allow.
    cover_all_parents: bool = False


class TableGenerationPlan(BaseModel):
    table: str
    #: Gemini's proposal, scaled from the user's base row count. Always clamped
    #: by the reconciler; a lookup table should be far smaller than a fact table.
    row_count: int = Field(ge=1)
    row_count_rationale: str = Field("", max_length=200)
    columns: list[ColumnGenerationPlan] = Field(default_factory=list)
    relation_rules: list[ColumnRelationRule] = Field(default_factory=list)
    aggregate_rules: list[AggregateRule] = Field(default_factory=list)
    foreign_key_distributions: list[ForeignKeyDistribution] = Field(default_factory=list)
    #: Column groups that should be unique even though the schema does not say
    #: so — typically a junction table's (parent_a, parent_b) pair.
    inferred_unique: list[list[str]] = Field(default_factory=list)

    def column(self, name: str) -> ColumnGenerationPlan | None:
        lowered = name.lower()
        return next((c for c in self.columns if c.column.lower() == lowered), None)

    @property
    def column_names(self) -> list[str]:
        return [c.column for c in self.columns]


class GenerationPlan(BaseModel):
    """A complete, executable description of a synthetic dataset."""

    #: One or two sentences. Also used as the dataset's display name.
    dataset_description: str = Field("", max_length=300)
    #: Free-form domain label, e.g. "hr", "restaurant", "library".
    domain: str = Field("", max_length=60)
    #: Cross-cutting notes from the user's instructions.
    global_notes: str | None = Field(None, max_length=500)
    tables: list[TableGenerationPlan] = Field(default_factory=list)

    def table(self, name: str) -> TableGenerationPlan | None:
        lowered = name.lower()
        return next((t for t in self.tables if t.table.lower() == lowered), None)

    @property
    def table_names(self) -> list[str]:
        return [t.table for t in self.tables]

    @property
    def total_rows(self) -> int:
        return sum(t.row_count for t in self.tables)

    def pool_keys(self) -> list[str]:
        """Distinct value-pool keys referenced across the plan."""
        keys: list[str] = []
        for table in self.tables:
            for column in table.columns:
                uses_pool = column.strategy is Strategy.LLM_POOL and column.pool_key
                if uses_pool and column.pool_key not in keys:
                    keys.append(column.pool_key)
        return keys
