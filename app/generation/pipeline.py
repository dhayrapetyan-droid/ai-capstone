"""The end-to-end generation workflow.

One entry point that runs the whole Phase-1 flow and traces it as a single
operation:

    schema + instructions
        -> generation plan          (Gemini structured output, or heuristics)
        -> value pools              (Gemini structured output, optional)
        -> deterministic generation
        -> validation
        -> deterministic repair, if needed
        -> re-validation

The UI and, later, the persistence layer both call this rather than assembling
the steps themselves, so the traced shape of a generation run is identical
wherever it was triggered from.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from app.config import Settings, get_settings
from app.ddlparse.graph import build_dependency_graph
from app.errors import GenerationValidationError
from app.generation.engine import generate_dataset
from app.generation.planner import PlanningResult, plan_generation
from app.generation.repair import repair_dataset
from app.generation.validator import ValidationReport, validate_dataset
from app.generation.valuepool import generate_value_pools
from app.llm.client import LLMClient
from app.models.plan import GenerationPlan
from app.models.schema import SchemaModel
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GenerationOutcome:
    """Everything a caller needs after a generation run."""

    frames: dict[str, pd.DataFrame]
    plan: GenerationPlan
    planning: PlanningResult
    report: ValidationReport
    row_counts: dict[str, int] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    pool_keys: list[str] = field(default_factory=list)
    repair_passes: int = 0
    repair_actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def is_valid(self) -> bool:
        return self.report.is_valid

    @property
    def total_rows(self) -> int:
        return sum(self.row_counts.values())


def generate(
    schema: SchemaModel,
    *,
    instructions: str = "",
    base_rows: int = 1000,
    seed: int = 42,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: Tracer | None = None,
    strict: bool = True,
) -> GenerationOutcome:
    """Run the full generation workflow.

    Args:
        strict: raise :class:`GenerationValidationError` if violations survive
            repair. Set False to inspect a partially valid dataset instead.

    Raises:
        GenerationValidationError: validation still failed after repair, and
            ``strict`` is True.
    """
    settings = settings or get_settings()
    tracer = tracer or get_tracer()

    if client is None:
        from app.llm.client import build_client

        client = build_client(settings)

    with tracer.trace(
        "data_generation",
        operation="generate_dataset",
        base_rows=base_rows,
        tables=len(schema.tables),
        source_dialect=schema.source_dialect,
    ) as trace:
        # 1. Plan — Gemini's semantic reasoning, reconciled against the schema.
        planning = plan_generation(
            schema,
            instructions=instructions,
            base_rows=base_rows,
            client=client,
            settings=settings,
            tracer=tracer,
        )
        plan = planning.plan

        # 2. Value pools — one batched call, only if the plan asked for any.
        with tracer.span("value_pools", operation="value_pools") as span:
            pools = generate_value_pools(
                plan, schema, client=client, settings=settings, tracer=tracer
            )
            span.update(column_count=len(pools))

        # 3. Generate — entirely deterministic from here on.
        graph = build_dependency_graph(schema)
        with tracer.span(
            "table_generation",
            operation="generate",
            cycle_count=len(graph.cycles),
            deferred_fks=len(graph.deferred),
        ) as span:
            generated = generate_dataset(schema, plan, seed=seed, pools=pools, graph=graph)
            span.update(
                row_counts=generated.total_rows, duration_ms=generated.duration_ms
            )

        # 4. Validate.
        expected = {t.table: t.row_count for t in plan.tables}
        with tracer.span("validation", operation="validate") as span:
            report = validate_dataset(
                generated.frames, schema, plan=plan, expected_row_counts=expected
            )
            span.update(violation_count=report.count, status="ok" if report.is_valid else "failed")

        # 5. Repair, only if something is wrong.
        repair_passes = 0
        repair_actions: list[str] = []
        if not report.is_valid:
            logger.warning("Validation found %d violation(s); repairing.", report.count)
            with tracer.span("repair", operation="repair") as span:
                repaired = repair_dataset(
                    generated.frames, schema, plan, report=report, seed=seed
                )
                report = repaired.report
                repair_passes = repaired.passes
                repair_actions = repaired.actions
                span.update(
                    repair_passes=repaired.passes,
                    violation_count=report.count,
                    status="ok" if report.is_valid else "failed",
                )

        trace.update(
            status="ok" if report.is_valid else "failed",
            row_counts=generated.total_rows,
            violation_count=report.count,
            repair_passes=repair_passes,
            offline_mode=planning.used_fallback,
        )

    outcome = GenerationOutcome(
        frames=generated.frames,
        plan=plan,
        planning=planning,
        report=report,
        row_counts=generated.row_counts,
        order=generated.order,
        pool_keys=sorted(pools),
        repair_passes=repair_passes,
        repair_actions=repair_actions,
        warnings=generated.warnings,
        duration_ms=generated.duration_ms,
    )

    if strict and not report.is_valid:
        raise GenerationValidationError(
            f"The generated data still violates {report.count} constraint(s) after "
            f"{repair_passes} repair pass(es).",
            detail="\n".join(str(v) for v in report.violations[:20]),
        )

    return outcome
