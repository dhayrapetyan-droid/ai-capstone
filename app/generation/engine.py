"""The generator: a reconciled plan in, a relationally valid dataset out.

This is where the project's central claim is actually enforced. Gemini decided
what the data should *mean*; from here on, nothing about integrity is left to it.

Order of operations, and why:

1. **Topological order.** Parents before children, so a foreign key can only
   ever be drawn from keys that already exist. Cycles are broken beforehand by
   deferring nullable foreign keys (see :mod:`app.ddlparse.graph`).
2. **Primary keys first**, as a contiguous pool per table. Children sample from
   that pool, which makes dangling references impossible by construction rather
   than something to detect and repair afterwards.
3. **Value columns**, each independently typed and bounded.
4. **Null masks**, skipping anything structural.
5. **Relation rules**, making each row internally coherent.
6. **Uniqueness**, enforced last within the table.
7. **Post-pass A: deferred foreign keys** — the cycle-breaking columns, now that
   both tables exist.
8. **Post-pass B: aggregates** — parent columns summarising their children.

Everything is driven by one seeded ``numpy.random.Generator``, so the same seed
and plan reproduce the dataset byte for byte.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.ddlparse.graph import DependencyGraph, build_dependency_graph
from app.generation.columns import generate_column
from app.generation.providers import ProviderContext, build_faker, resolve_locale
from app.generation.rules import apply_aggregate_rule, apply_relation_rules
from app.models.plan import (
    ColumnGenerationPlan,
    FanoutKind,
    GenerationPlan,
    Strategy,
    TableGenerationPlan,
)
from app.models.schema import BaseType, Column, SchemaModel, Table

logger = logging.getLogger(__name__)


def set_column(frame: pd.DataFrame, name: str, values) -> None:  # noqa: ANN001
    """Replace a column, keeping object dtype.

    Assigning a plain list lets pandas re-infer the dtype, which silently turns
    an integer key column into float64 the moment a NULL is written into it —
    and a float where the schema says INTEGER fails validation. Forcing object
    dtype keeps generated values exactly as produced.
    """
    frame[name] = pd.Series(list(values), index=frame.index, dtype=object)


# --------------------------------------------------------------------------- #
# Public helpers
# --------------------------------------------------------------------------- #
# These four were methods on the generator until the editor needed them. They
# take their randomness as an argument rather than reading a generator's shared
# stream, which is what lets an edit re-run one of them against one column
# without disturbing anything else. The generator's methods now delegate here, so
# there is exactly one implementation of each rule.


def sample_parent_keys(
    parent_keys: np.ndarray,
    n: int,
    *,
    rng: np.random.Generator,
    kind: FanoutKind = FanoutKind.UNIFORM,
    cover_all: bool = False,
    unique: bool = False,
) -> np.ndarray:
    """Draw ``n`` values from a parent's key pool with the requested shape.

    Every value comes from ``parent_keys``, so a child's foreign key cannot
    dangle: referential integrity holds by construction rather than being
    checked afterwards.
    """
    if len(parent_keys) == 0:
        return np.array([], dtype=object)

    if unique:
        # A one-to-one relationship: never reuse a parent key.
        take = min(n, len(parent_keys))
        chosen = rng.choice(parent_keys, size=take, replace=False)
        if take < n:
            # Reconciliation should have prevented this; pad defensively.
            extra = rng.choice(parent_keys, size=n - take, replace=True)
            chosen = np.concatenate([chosen, extra])
        return chosen

    match kind:
        case FanoutKind.ZIPF:
            # A few parents dominate, which is what makes "top N by count"
            # questions produce an interesting answer.
            ranks = np.arange(1, len(parent_keys) + 1)
            weights = 1.0 / ranks**1.2
            weights /= weights.sum()
            shuffled = rng.permutation(parent_keys)
            indices = rng.choice(len(shuffled), size=n, p=weights)
            values = shuffled[indices]

        case FanoutKind.NORMAL:
            centre = rng.normal(len(parent_keys) / 2, max(len(parent_keys) / 6, 1), size=n)
            indices = np.clip(centre.astype(int), 0, len(parent_keys) - 1)
            values = parent_keys[indices]

        case _:
            indices = rng.integers(0, len(parent_keys), size=n)
            values = parent_keys[indices]

    if cover_all and n >= len(parent_keys):
        # Guarantee every parent is referenced at least once.
        values = values.copy()
        positions = rng.choice(n, size=len(parent_keys), replace=False)
        values[positions] = parent_keys

    return values


def apply_templates(
    frame: pd.DataFrame,
    table: Table,
    table_plan: TableGenerationPlan,
    *,
    only: Collection[str] | None = None,
) -> list[str]:
    """Fill columns composed from their siblings, e.g. an email from a name.

    ``only`` restricts the work to named columns, which is what an edit needs: if
    a template reads a column that just changed it has to be re-rendered, and the
    templates that read nothing relevant must be left exactly as they are.

    Returns the columns it wrote.
    """
    wanted = None if only is None else {name.lower() for name in only}
    written: list[str] = []

    for column_plan in table_plan.columns:
        if column_plan.strategy is not Strategy.TEMPLATE or not column_plan.template:
            continue
        if wanted is not None and column_plan.column.lower() not in wanted:
            continue
        column = table.column(column_plan.column)
        if column is None:
            continue

        limit = column.type.max_text_length()
        values: list[str] = []
        for position in range(len(frame)):
            row = {name: frame.at[frame.index[position], name] for name in frame.columns}
            try:
                rendered = column_plan.template.format(**row)
            except (KeyError, IndexError, ValueError):
                rendered = ""
            if column_plan.unique:
                rendered = f"{rendered}{position}"
            values.append(rendered[:limit] if limit else rendered)
        set_column(frame, column_plan.column, values)
        written.append(column_plan.column)

    return written


def disambiguate(frame: pd.DataFrame, column: Column, index: pd.Index) -> None:
    """Replace duplicate values with fresh ones that cannot collide."""
    taken = set(frame[column.name].dropna().tolist())
    limit = column.type.max_text_length()
    replacements: list[Any] = []

    if column.type.base.is_integer:
        numeric = pd.to_numeric(frame[column.name], errors="coerce")
        candidate = int(numeric.max()) + 1 if numeric.notna().any() else 1
        for _ in index:
            while candidate in taken:
                candidate += 1
            taken.add(candidate)
            replacements.append(candidate)
            candidate += 1
    else:
        for position, row in enumerate(index):
            base = frame.at[row, column.name]
            base = "" if base is None else str(base)
            suffix = position
            candidate = f"{base}{suffix}"
            if limit and len(candidate) > limit:
                keep = max(limit - len(str(suffix)), 0)
                candidate = f"{base[:keep]}{suffix}"
            while candidate in taken:
                suffix += 1
                candidate = f"{base}{suffix}"
                if limit and len(candidate) > limit:
                    keep = max(limit - len(str(suffix)), 0)
                    candidate = f"{base[:keep]}{suffix}"
            taken.add(candidate)
            replacements.append(candidate)

    frame.loc[index, column.name] = replacements


def make_column_unique(frame: pd.DataFrame, column: Column) -> None:
    series = frame[column.name]
    duplicated = series.duplicated() & series.notna()
    if duplicated.any():
        disambiguate(frame, column, frame.index[duplicated])


def enforce_uniqueness(
    frame: pd.DataFrame, table: Table, table_plan: TableGenerationPlan
) -> None:
    """Guarantee single-column and multi-column uniqueness before validation."""
    for column in table.columns:
        if not (column.is_unique or column.is_primary_key):
            continue
        if column.name not in frame.columns:
            continue
        make_column_unique(frame, column)

    groups = [list(table.primary_key)] if len(table.primary_key) > 1 else []
    groups.extend(table.unique_constraints)
    groups.extend(g for g in table_plan.inferred_unique if all(c in frame.columns for c in g))

    for group in groups:
        if not group or not all(c in frame.columns for c in group):
            continue
        duplicated = frame.duplicated(subset=group)
        if not duplicated.any():
            continue
        # Disambiguate on the group's last column, which is the least likely to
        # be a foreign key we would break by changing.
        last = group[-1]
        column = table.column(last)
        if column is None or table.foreign_key_for(last):
            continue
        disambiguate(frame, column, frame.index[duplicated])


@dataclass(slots=True)
class GenerationResult:
    """Generated tables plus everything worth reporting about the run."""

    frames: dict[str, pd.DataFrame]
    #: Generation order actually used.
    order: list[str] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    #: Non-fatal notes: rules skipped, values truncated, and so on.
    warnings: list[str] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def total_rows(self) -> int:
        return sum(self.row_counts.values())


class _Generator:
    def __init__(
        self,
        schema: SchemaModel,
        plan: GenerationPlan,
        *,
        seed: int,
        pools: dict[str, list[str]] | None = None,
        graph: DependencyGraph | None = None,
    ) -> None:
        self.schema = schema
        self.plan = plan
        self.seed = seed
        self.pools = pools or {}
        self.graph = graph or build_dependency_graph(schema)
        self.rng = np.random.default_rng(seed)
        self.frames: dict[str, pd.DataFrame] = {}
        #: table -> primary-key values, so children can sample them.
        self.key_pools: dict[str, np.ndarray] = {}
        self.warnings: list[str] = []
        self._faker_cache: dict[str, Any] = {}

    # ------------------------------------------------------------- helpers --

    def _faker(self, locale_hint: str | None):  # noqa: ANN202
        """One Faker per locale, seeded once, reused across columns."""
        locale = resolve_locale(locale_hint)
        if locale not in self._faker_cache:
            self._faker_cache[locale] = build_faker(locale, self.seed)
        return self._faker_cache[locale]

    def _provider_context(
        self, column_plan: ColumnGenerationPlan, column: Column
    ) -> ProviderContext:
        return ProviderContext(
            rng=self.rng,
            faker=self._faker(column_plan.locale_hint),
            plan=column_plan,
            unique=column_plan.unique or column.is_unique or column.is_primary_key,
            max_length=column.type.max_text_length(),
        )

    # --------------------------------------------------------- primary keys --

    def _generate_primary_key(
        self, table: Table, table_plan: TableGenerationPlan, n: int
    ) -> dict[str, list[Any]]:
        """Key values for a table, contiguous where possible."""
        columns: dict[str, list[Any]] = {}

        for name in table.primary_key:
            column = table.column(name)
            if column is None:
                continue
            if table.foreign_key_for(name):
                # Also a foreign key — the foreign-key pass owns it, so that its
                # values come from the parent rather than from a counter.
                continue
            column_plan = table_plan.column(name)

            if column.type.base is BaseType.UUID:
                context = self._provider_context(column_plan, column)
                from app.generation.providers import generate_values

                columns[name] = generate_values(context, n)
            elif column.type.base.is_integer:
                columns[name] = list(range(1, n + 1))
            elif column_plan is not None:
                columns[name] = generate_column(
                    plan=column_plan,
                    column=column,
                    n=n,
                    rng=self.rng,
                    context=self._provider_context(column_plan, column),
                    pools=self.pools,
                )
            else:
                columns[name] = [f"{table.name}-{i}" for i in range(1, n + 1)]

        # A composite key needs the *combination* to be unique, which random
        # component values do not guarantee.
        if len(table.primary_key) > 1 and columns:
            columns = self._deduplicate_composite_key(table, columns, n)

        return columns

    def _deduplicate_composite_key(
        self, table: Table, columns: dict[str, list[Any]], n: int
    ) -> dict[str, list[Any]]:
        names = [name for name in table.primary_key if name in columns]
        frame = pd.DataFrame({name: columns[name] for name in names})
        duplicated = frame.duplicated()

        if not duplicated.any():
            return columns

        # Make the last key component distinct per duplicate group.
        last = names[-1]
        column = table.column(last)
        values = list(columns[last])
        counter = 0
        for position, is_duplicate in enumerate(duplicated):
            if not is_duplicate:
                continue
            counter += 1
            if column is not None and column.type.base.is_integer:
                values[position] = n + counter
            else:
                values[position] = f"{values[position]}-{counter}"
        columns[last] = values
        return columns

    # -------------------------------------------------------- foreign keys --

    def _sample_parent_keys(
        self,
        parent_keys: np.ndarray,
        n: int,
        *,
        kind: FanoutKind,
        cover_all: bool,
        unique: bool,
    ) -> np.ndarray:
        return sample_parent_keys(
            parent_keys, n, rng=self.rng, kind=kind, cover_all=cover_all, unique=unique
        )

    def _generate_foreign_keys(
        self, table: Table, table_plan: TableGenerationPlan, n: int
    ) -> dict[str, list[Any]]:
        columns: dict[str, list[Any]] = {}
        deferred = self.graph.deferred_columns(table.name)

        distributions = {
            column: distribution
            for distribution in table_plan.foreign_key_distributions
            for column in distribution.columns
        }

        for foreign_key in table.foreign_keys:
            if foreign_key.ref_table == table.name:
                continue  # self-reference: filled after the keys exist

            for local, referenced in zip(
                foreign_key.columns, foreign_key.ref_columns, strict=True
            ):
                if local in deferred:
                    # Broken cycle: left NULL now, filled in post-pass A.
                    columns[local] = [None] * n
                    continue

                parent_frame = self.frames.get(foreign_key.ref_table)
                if parent_frame is None or referenced not in parent_frame.columns:
                    columns[local] = [None] * n
                    self.warnings.append(
                        f"{table.name}.{local}: parent '{foreign_key.ref_table}' was "
                        f"unavailable, so the column was left empty."
                    )
                    continue

                column = table.column(local)
                distribution = distributions.get(local)
                values = self._sample_parent_keys(
                    parent_frame[referenced].to_numpy(),
                    n,
                    kind=distribution.kind if distribution else FanoutKind.UNIFORM,
                    cover_all=distribution.cover_all_parents if distribution else False,
                    unique=bool(column and (column.is_unique or column.is_primary_key)),
                )
                columns[local] = list(values)

        return columns

    def _fill_self_references(self, table: Table, frame: pd.DataFrame) -> None:
        """Point a table's self-referencing keys at rows of the same table."""
        for foreign_key in table.self_referencing_fks:
            for local, referenced in zip(
                foreign_key.columns, foreign_key.ref_columns, strict=True
            ):
                if referenced not in frame.columns:
                    continue
                column = table.column(local)
                pool = frame[referenced].to_numpy()
                values = self._sample_parent_keys(
                    pool, len(frame), kind=FanoutKind.UNIFORM, cover_all=False, unique=False
                )
                set_column(frame, local, values)

                # A row must not reference itself.
                clash = frame[local] == frame[referenced]
                if clash.any() and len(pool) > 1:
                    shifted = np.roll(pool, 1)
                    mapping = dict(zip(pool, shifted, strict=True))
                    frame.loc[clash, local] = frame.loc[clash, local].map(mapping)

                # Nullable self-references are usually sparse in real data.
                if column is not None and column.nullable:
                    blank = self.rng.random(len(frame)) < 0.7
                    frame.loc[blank, local] = None

    # ------------------------------------------------------------- one table --

    def _generate_table(self, table: Table) -> pd.DataFrame:
        table_plan = self.plan.table(table.name)
        if table_plan is None:
            raise ValueError(f"no plan for table '{table.name}'")

        n = table_plan.row_count
        data: dict[str, list[Any]] = {}

        data.update(self._generate_primary_key(table, table_plan, n))
        data.update(self._generate_foreign_keys(table, table_plan, n))

        structural = set(data)
        for column in table.columns:
            if column.name in structural:
                continue
            column_plan = table_plan.column(column.name)
            if column_plan is None:
                data[column.name] = [None] * n
                continue
            if column_plan.strategy is Strategy.TEMPLATE:
                continue  # needs its sibling columns; filled below
            data[column.name] = generate_column(
                plan=column_plan,
                column=column,
                n=n,
                rng=self.rng,
                context=self._provider_context(column_plan, column),
                pools=self.pools,
            )

        # Object dtype throughout. Generated tables are deliberately nullable in
        # places, and pandas refuses to put NULL into a bool or int column; using
        # Python objects keeps every column uniformly assignable and preserves
        # exact Decimal values on the way to PostgreSQL and CSV.
        frame = pd.DataFrame(
            {
                name: pd.Series(data.get(name, [None] * n), dtype=object)
                for name in table.column_names
            }
        )

        self._apply_templates(frame, table, table_plan)
        self._fill_self_references(table, frame)
        self._apply_null_masks(frame, table, table_plan)

        problems = apply_relation_rules(
            frame,
            table_plan.relation_rules,
            table=table,
            schema=self.schema,
            frames=self.frames,
            rng=self.rng,
        )
        self.warnings.extend(problems)

        self._enforce_uniqueness(frame, table, table_plan)
        return frame

    def _apply_templates(
        self, frame: pd.DataFrame, table: Table, table_plan: TableGenerationPlan
    ) -> None:
        apply_templates(frame, table, table_plan)

    def _apply_null_masks(
        self, frame: pd.DataFrame, table: Table, table_plan: TableGenerationPlan
    ) -> None:
        """Blank optional values, so NULL handling is genuinely exercised."""
        deferred = self.graph.deferred_columns(table.name)

        for column in table.columns:
            if not column.nullable or column.is_primary_key:
                continue
            if column.name in deferred:
                continue  # already NULL by design, filled in post-pass A
            column_plan = table_plan.column(column.name)
            if column_plan is None or column_plan.nullable_probability <= 0:
                continue
            if column_plan.unique or column.is_unique:
                continue

            mask = self.rng.random(len(frame)) < column_plan.nullable_probability
            if mask.any():
                frame.loc[mask, column.name] = None

    def _enforce_uniqueness(
        self, frame: pd.DataFrame, table: Table, table_plan: TableGenerationPlan
    ) -> None:
        enforce_uniqueness(frame, table, table_plan)

    # ------------------------------------------------------------ post-passes --

    def _fill_deferred_foreign_keys(self) -> None:
        """Post-pass A: populate the columns that were deferred to break a cycle."""
        for deferred in self.graph.deferred:
            table = self.schema.table(deferred.table)
            frame = self.frames.get(deferred.table)
            if table is None or frame is None or frame.empty:
                continue

            parent_frame = self.frames.get(deferred.foreign_key.ref_table)
            if parent_frame is None or parent_frame.empty:
                continue

            for local, referenced in zip(
                deferred.foreign_key.columns, deferred.foreign_key.ref_columns, strict=True
            ):
                if referenced not in parent_frame.columns:
                    continue
                column = table.column(local)
                values = self._sample_parent_keys(
                    parent_frame[referenced].to_numpy(),
                    len(frame),
                    kind=FanoutKind.UNIFORM,
                    cover_all=False,
                    unique=bool(column and column.is_unique),
                )
                set_column(frame, local, values)

                # These are managerial links in practice: present, but not for
                # every row. Keep some NULL where the schema allows it.
                if column is not None and column.nullable:
                    blank = self.rng.random(len(frame)) < 0.3
                    frame.loc[blank, local] = None

    def _apply_aggregates(self) -> None:
        """Post-pass B: parent columns computed from their children."""
        for table_plan in self.plan.tables:
            table = self.schema.table(table_plan.table)
            parent_frame = self.frames.get(table_plan.table)
            if table is None or parent_frame is None or not table.primary_key:
                continue

            for rule in table_plan.aggregate_rules:
                child_frame = self.frames.get(rule.child_table)
                if child_frame is None:
                    continue
                apply_aggregate_rule(
                    parent_frame,
                    rule,
                    parent_table=table,
                    child_frame=child_frame,
                    parent_key=table.primary_key[0],
                )

    # ------------------------------------------------------------------- run --

    def run(self) -> GenerationResult:
        started = time.perf_counter()

        for name in self.graph.order:
            table = self.schema.table(name)
            if table is None:
                continue
            logger.debug("Generating %s", name)
            self.frames[name] = self._generate_table(table)

        self._fill_deferred_foreign_keys()
        self._apply_aggregates()

        return GenerationResult(
            frames=self.frames,
            order=list(self.graph.order),
            row_counts={name: len(frame) for name, frame in self.frames.items()},
            warnings=self.warnings,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )


def generate_dataset(
    schema: SchemaModel,
    plan: GenerationPlan,
    *,
    seed: int = 42,
    pools: dict[str, list[str]] | None = None,
    graph: DependencyGraph | None = None,
) -> GenerationResult:
    """Execute a reconciled generation plan.

    The plan must already have been through :func:`app.generation.reconcile.reconcile_plan`;
    this function assumes every table and column is present and consistent.
    """
    return _Generator(schema, plan, seed=seed, pools=pools, graph=graph).run()
