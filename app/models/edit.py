"""The edit plan — Gemini's structured description of how to change existing data.

Same division of labour as :mod:`app.models.plan`, one layer down. Gemini decides
what an edit *means*; :mod:`app.generation.editreconcile` decides whether it is
legal; :mod:`app.generation.editor` applies it. The model never sees or produces
rows, never emits SQL, and never emits an expression.

The governing idea is that **an edit is a typed diff against the stored
:class:`~app.models.plan.GenerationPlan`**, not a new operation on data. Every
:class:`EditOperationKind` writes exactly one field group that already exists on
``ColumnGenerationPlan`` or ``TableGenerationPlan``, so once the diff is applied
the existing reconciler re-checks the whole plan against the schema and clamps
anything illegal. The edit vocabulary cannot express something the reconciler
does not already know how to override.

Schema-design constraints are identical to :mod:`app.models.plan` — no ``dict``
fields, ``float`` never ``Decimal``, ISO-8601 date strings, every optional field
defaulted, ``max_length`` on prose. See that module's docstring for why.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from app.models.plan import FanoutKind, NumericDistribution, SemanticType


class EditOperationKind(StrEnum):
    """What kind of change an operation makes.

    Each member maps onto one field group of a column or table plan. The mapping
    is the whole safety argument: there is no member that reaches outside what
    the reconciler already guards.
    """

    #: Change which categories appear, and how often.
    SET_CATEGORICAL_WEIGHTS = "SET_CATEGORICAL_WEIGHTS"
    #: Change a numeric column's distribution, range, or precision.
    SET_NUMERIC_RANGE = "SET_NUMERIC_RANGE"
    #: Change a date or timestamp column's bounds.
    SET_DATE_RANGE = "SET_DATE_RANGE"
    #: Change how often a nullable column is empty.
    SET_NULL_RATE = "SET_NULL_RATE"
    #: Give every selected row the same value.
    SET_CONSTANT = "SET_CONSTANT"
    #: Change the Faker locale, e.g. to make names Armenian.
    SET_LOCALE = "SET_LOCALE"
    #: Reinterpret what a column means, e.g. SHORT_TEXT to JOB_TITLE.
    SET_SEMANTIC_TYPE = "SET_SEMANTIC_TYPE"
    #: Fill a column from a Gemini-generated pool of realistic values.
    SET_VALUE_POOL = "SET_VALUE_POOL"
    #: Same plan, different values — "regenerate this, I don't like it".
    RESAMPLE_COLUMN = "RESAMPLE_COLUMN"
    #: Change how child rows spread across parent rows.
    SET_FANOUT = "SET_FANOUT"
    #: Change a table's size. Accepted by the vocabulary, then refused — see
    #: editreconcile. Present so the model reaches for it explicitly instead of
    #: smuggling the intent into some other operation's rationale.
    SET_ROW_COUNT = "SET_ROW_COUNT"


class FilterOp(StrEnum):
    """Comparison operators a row filter may use."""

    EQ = "EQ"
    NE = "NE"
    LT = "LT"
    LTE = "LTE"
    GT = "GT"
    GTE = "GTE"
    IN = "IN"
    BETWEEN = "BETWEEN"


#: How many literal values each operator takes. ``None`` means "one or more".
FILTER_ARITY: dict[FilterOp, int | None] = {
    FilterOp.EQ: 1,
    FilterOp.NE: 1,
    FilterOp.LT: 1,
    FilterOp.LTE: 1,
    FilterOp.GT: 1,
    FilterOp.GTE: 1,
    FilterOp.IN: None,
    FilterOp.BETWEEN: 2,
}


class RowFilter(BaseModel):
    """Which rows an operation applies to. Same table only — no joins.

    A closed operator enum over literal values, never a free-text expression:
    there is no parser here, and therefore no SQL or ``eval`` surface. Values
    arrive as strings and are coerced against the column's declared type when the
    mask is built.

    Filtering *by* a primary or foreign key is allowed — reading a key to select
    rows is safe. Only an operation's *target* column is restricted.
    """

    column: str
    op: FilterOp = FilterOp.EQ
    #: Literal comparison values. Count must match the operator's arity.
    values: list[str] = Field(default_factory=list, max_length=50)


class EditOperation(BaseModel):
    """One change to one column, optionally scoped to a subset of rows."""

    kind: EditOperationKind
    table: str
    #: Empty only for table-scoped kinds such as SET_ROW_COUNT.
    column: str = ""
    #: ANDed together. Empty means the whole column.
    filters: list[RowFilter] = Field(default_factory=list, max_length=8)
    #: One short clause of rationale, shown in the UI audit trail.
    reason: str = Field("", max_length=200)
    #: The fragment of the user's instruction that motivated this operation.
    user_request: str = Field("", max_length=300)

    # -- payloads. One group per kind; all optional, all defaulted, so the
    #    response schema's `required` list stays as short as possible.
    allowed_values: list[str] = Field(default_factory=list)
    value_weights: list[float] = Field(default_factory=list)
    numeric: NumericDistribution | None = None
    date_min: str | None = None
    date_max: str | None = None
    #: ``None`` means "not specified". 0.0 is a real request: never null.
    null_rate: float | None = Field(None, ge=0.0, le=1.0)
    constant_value: str | None = None
    locale_hint: str | None = None
    semantic_type: SemanticType | None = None
    pool_key: str | None = None
    pool_size: int | None = Field(None, ge=20, le=400)
    #: What the pool should contain, e.g. "Armenian restaurant names".
    pool_description: str = Field("", max_length=200)
    fanout: FanoutKind | None = None
    cover_all_parents: bool | None = None
    row_count: int | None = Field(None, ge=1)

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
    def target(self) -> str:
        """``table.column``, or just the table for table-scoped operations."""
        return f"{self.table}.{self.column}" if self.column else self.table


class UnexpressedEdit(BaseModel):
    """Something the user asked for that this vocabulary cannot say.

    Exists so nothing is ever silently dropped. Kept distinct from an
    ``EditRejection``, because the two mean different things when debugging: this
    is *the model* reporting a vocabulary gap, a rejection is *the code* refusing
    something the model did manage to say.
    """

    request: str = Field(max_length=300)
    reason: str = Field(max_length=200)


class EditPlan(BaseModel):
    """A complete description of how to change an existing dataset."""

    #: One or two sentences restating the request, so the UI can confirm that the
    #: instruction was understood the way the user meant it.
    interpretation: str = Field("", max_length=400)
    operations: list[EditOperation] = Field(default_factory=list)
    unexpressed: list[UnexpressedEdit] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.operations

    @property
    def tables(self) -> list[str]:
        """Distinct tables the operations touch, in first-mentioned order."""
        seen: list[str] = []
        for operation in self.operations:
            if operation.table not in seen:
                seen.append(operation.table)
        return seen
