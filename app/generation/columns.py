"""Strategy -> a column's worth of values, correctly typed for its SQL column.

Each function here produces values that already satisfy the column's *physical*
constraints: an INTEGER gets Python ints, a NUMERIC(10,2) is rounded to two
decimals and clamped inside the type's range, a VARCHAR(20) is never longer than
twenty characters.

Semantic constraints (foreign keys, cross-column rules, aggregates) are applied
afterwards by :mod:`app.generation.rules` and the engine. The split keeps this
module purely about producing a well-typed array.
"""

from __future__ import annotations

import datetime as dt
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np

from app.generation.providers import ProviderContext, generate_values
from app.models.plan import ColumnGenerationPlan, DistributionKind, Strategy
from app.models.schema import BaseType, Column

#: Characters a PATTERN may substitute.
_PATTERN_DIGITS = "0123456789"
_PATTERN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_EPOCH = dt.date(1970, 1, 1)


# --------------------------------------------------------------------------- #
# Numeric
# --------------------------------------------------------------------------- #


def _draw_numeric(
    rng: np.random.Generator, plan: ColumnGenerationPlan, n: int
) -> np.ndarray:
    """Raw draws from the planned distribution, before clamping or rounding."""
    numeric = plan.numeric
    low = 0.0 if numeric is None or numeric.minimum is None else float(numeric.minimum)
    high = 1.0 if numeric is None or numeric.maximum is None else float(numeric.maximum)
    if high < low:
        low, high = high, low

    kind = numeric.kind if numeric else DistributionKind.UNIFORM
    span = high - low

    match kind:
        case DistributionKind.NORMAL:
            mean = numeric.mean if numeric and numeric.mean is not None else (low + high) / 2
            stddev = (
                numeric.stddev
                if numeric and numeric.stddev is not None and numeric.stddev > 0
                else (span / 6 if span > 0 else 1.0)
            )
            values = rng.normal(mean, stddev, size=n)

        case DistributionKind.LOGNORMAL:
            # Shape the lognormal so most mass lands in the requested range: the
            # median sits at the geometric middle and sigma spreads to the bounds.
            safe_low = max(low, 1e-6)
            safe_high = max(high, safe_low * 1.001)
            log_low, log_high = np.log(safe_low), np.log(safe_high)
            mu = (log_low + log_high) / 2
            sigma = max((log_high - log_low) / 6, 1e-6)
            values = rng.lognormal(mu, sigma, size=n)

        case DistributionKind.EXPONENTIAL:
            # Scaled so the mean sits a third of the way up the range, which is
            # what counts and quantities actually look like.
            scale = span / 3 if span > 0 else 1.0
            values = low + rng.exponential(scale, size=n)

        case _:
            values = rng.uniform(low, high, size=n)

    # A deliberate sprinkle of outliers, when asked for.
    if numeric is not None and numeric.outlier_fraction > 0 and span > 0:
        mask = rng.random(n) < numeric.outlier_fraction
        if mask.any():
            values = values.copy()
            values[mask] = rng.uniform(low, high + span * 0.5, size=int(mask.sum()))

    return np.clip(values, low, high)


def _quantize(values: np.ndarray, decimals: int) -> list[Any]:
    """Round to a fixed number of decimals, returning exact Decimals.

    Decimal rather than float: a NUMERIC(10,2) column must round-trip through
    PostgreSQL and CSV without 0.1 + 0.2 artefacts appearing in the data.
    """
    exponent = Decimal(1).scaleb(-decimals)
    return [
        Decimal(float(v)).quantize(exponent, rounding=ROUND_HALF_UP) for v in values
    ]


def generate_numeric(
    rng: np.random.Generator, plan: ColumnGenerationPlan, column: Column, n: int
) -> list[Any]:
    values = _draw_numeric(rng, plan, n)

    bounds = column.type.value_bounds()
    if bounds is not None:
        values = np.clip(values, float(bounds[0]), float(bounds[1]))

    if column.type.base.is_integer:
        return [int(round(float(v))) for v in values]

    if column.type.base in (BaseType.REAL, BaseType.DOUBLE):
        decimals = plan.numeric.decimals if plan.numeric and plan.numeric.decimals else 4
        return [round(float(v), decimals) for v in values]

    decimals = column.type.scale if column.type.scale is not None else 2
    if plan.numeric and plan.numeric.decimals is not None:
        # The column's scale is a hard limit; the plan may only ask for fewer.
        decimals = (
            min(plan.numeric.decimals, decimals)
            if column.type.scale is not None
            else plan.numeric.decimals
        )

    quantized = _quantize(values, decimals)
    # Rounding can nudge a value past the type limit (9.999 -> 10.00), so clamp
    # once more after quantisation.
    if bounds is not None:
        low, high = bounds
        quantized = [min(max(v, low), high) for v in quantized]
    return quantized


# --------------------------------------------------------------------------- #
# Temporal
# --------------------------------------------------------------------------- #


def generate_dates(
    rng: np.random.Generator, plan: ColumnGenerationPlan, column: Column, n: int
) -> list[Any]:
    low = plan.parsed_date_min or dt.date(2015, 1, 1)
    high = plan.parsed_date_max or dt.date(2025, 1, 1)
    if high < low:
        low, high = high, low

    span_days = max((high - low).days, 1)
    offsets = rng.integers(0, span_days + 1, size=n)

    if column.type.base is BaseType.DATE:
        return [low + dt.timedelta(days=int(offset)) for offset in offsets]

    # Timestamps get a time-of-day, weighted toward working hours so that
    # "hourly activity" style questions produce a believable shape.
    hours = np.clip(rng.normal(13, 4, size=n), 0, 23).astype(int)
    minutes = rng.integers(0, 60, size=n)
    seconds = rng.integers(0, 60, size=n)

    return [
        dt.datetime.combine(
            low + dt.timedelta(days=int(offset)),
            dt.time(int(hour), int(minute), int(second)),
        )
        for offset, hour, minute, second in zip(offsets, hours, minutes, seconds, strict=True)
    ]


def generate_times(rng: np.random.Generator, n: int) -> list[dt.time]:
    hours = rng.integers(0, 24, size=n)
    minutes = rng.integers(0, 60, size=n)
    return [dt.time(int(h), int(m)) for h, m in zip(hours, minutes, strict=True)]


# --------------------------------------------------------------------------- #
# Categorical, boolean, pattern
# --------------------------------------------------------------------------- #


def generate_categorical(
    rng: np.random.Generator, plan: ColumnGenerationPlan, column: Column, n: int
) -> list[Any]:
    values = plan.allowed_values or column.allowed_values or ["unknown"]

    probabilities: np.ndarray | None = None
    if plan.value_weights and len(plan.value_weights) == len(values):
        weights = np.array(plan.value_weights, dtype=float)
        total = weights.sum()
        if total > 0 and (weights >= 0).all():
            probabilities = weights / total

    indices = rng.choice(len(values), size=n, p=probabilities)
    return [values[i] for i in indices]


def generate_boolean(
    rng: np.random.Generator, plan: ColumnGenerationPlan, n: int
) -> list[bool]:
    # Honour a weighting if the plan expressed one as two categorical weights.
    probability = 0.5
    if len(plan.value_weights) == 2 and sum(plan.value_weights) > 0:
        probability = plan.value_weights[0] / sum(plan.value_weights)
    return [bool(v) for v in rng.random(n) < probability]


def generate_pattern(
    rng: np.random.Generator, pattern: str, column: Column, n: int
) -> list[str]:
    """Expand a template where ``#`` is a random digit and ``?`` a random letter."""
    digit_positions = pattern.count("#")
    letter_positions = pattern.count("?")

    digits = rng.integers(0, 10, size=(n, max(digit_positions, 1)))
    letters = rng.integers(0, len(_PATTERN_LETTERS), size=(n, max(letter_positions, 1)))
    limit = column.type.max_text_length()

    values: list[str] = []
    for row in range(n):
        out: list[str] = []
        digit_index = letter_index = 0
        for character in pattern:
            if character == "#":
                out.append(_PATTERN_DIGITS[digits[row][digit_index]])
                digit_index += 1
            elif character == "?":
                out.append(_PATTERN_LETTERS[letters[row][letter_index]])
                letter_index += 1
            else:
                out.append(character)
        value = "".join(out)
        values.append(value[:limit] if limit else value)
    return values


def generate_constant(plan: ColumnGenerationPlan, column: Column, n: int) -> list[Any]:
    raw = plan.constant_value
    if raw is None:
        return [None] * n
    if column.type.base.is_integer:
        try:
            return [int(raw)] * n
        except ValueError:
            return [0] * n
    if column.type.base is BaseType.BOOLEAN:
        return [raw.strip().lower() in {"true", "t", "1", "yes"}] * n
    return [raw] * n


def generate_pool(
    rng: np.random.Generator, pool: list[str], column: Column, n: int
) -> list[str]:
    """Sample from a Gemini-generated pool of realistic values."""
    if not pool:
        pool = ["unknown"]
    limit = column.type.max_text_length()
    indices = rng.integers(0, len(pool), size=n)
    return [pool[i][:limit] if limit else pool[i] for i in indices]


def generate_sequential(start: int, n: int) -> list[int]:
    """Primary-key values. Contiguous, so foreign keys can sample them directly."""
    return list(range(start, start + n))


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #


def generate_column(
    *,
    plan: ColumnGenerationPlan,
    column: Column,
    n: int,
    rng: np.random.Generator,
    context: ProviderContext,
    pools: dict[str, list[str]] | None = None,
) -> list[Any]:
    """Produce ``n`` values for one column, correctly typed.

    Foreign keys, templates, and derived columns are not handled here: they need
    other columns or other tables, so the engine fills them in afterwards.
    """
    pools = pools or {}

    match plan.strategy:
        case Strategy.SEQUENTIAL:
            return generate_sequential(1, n)

        case Strategy.CATEGORICAL:
            return generate_categorical(rng, plan, column, n)

        case Strategy.NUMERIC_DISTRIBUTION:
            return generate_numeric(rng, plan, column, n)

        case Strategy.DATE_RANGE:
            if column.type.base is BaseType.TIME:
                return generate_times(rng, n)
            return generate_dates(rng, plan, column, n)

        case Strategy.BOOLEAN:
            return generate_boolean(rng, plan, n)

        case Strategy.PATTERN:
            return generate_pattern(rng, plan.pattern or "########", column, n)

        case Strategy.CONSTANT:
            return generate_constant(plan, column, n)

        case Strategy.LLM_POOL:
            pool = pools.get(plan.pool_key or "", [])
            if pool:
                return generate_pool(rng, pool, column, n)
            # No pool available (offline, or the call failed): fall through to
            # Faker rather than producing placeholder text.
            return generate_values(context, n)

        case _:
            return _coerce_to_column_type(generate_values(context, n), column, rng, plan, n)


def _coerce_to_column_type(
    values: list[Any],
    column: Column,
    rng: np.random.Generator,
    plan: ColumnGenerationPlan,
    n: int,
) -> list[Any]:
    """Guard against a text provider landing on a non-text column.

    The reconciler already prevents most of this, but a FAKER strategy on, say,
    an INTEGER column is still possible, and silently writing strings into it
    would only surface as a database error much later.
    """
    base = column.type.base
    if base.is_textual or base is BaseType.UUID:
        return values
    if base.is_numeric:
        return generate_numeric(rng, plan, column, n)
    if base.is_temporal:
        return generate_dates(rng, plan, column, n)
    if base is BaseType.BOOLEAN:
        return generate_boolean(rng, plan, n)
    return values
