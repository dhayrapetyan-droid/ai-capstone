"""Turn a schema plus the user's instructions into a validated generation plan.

This is the first of the application's Gemini structured-output calls, and the
one that carries the most weight: it is where natural language becomes an
executable specification.

The flow is deliberately defensive:

    schema + instructions
        -> Gemini structured output   (or the heuristic planner, offline)
        -> reconcile against the schema
        -> a plan guaranteed to be executable

Only schema *metadata* is sent — table names, column names, types, constraints,
relationships. No data, ever, and nothing about previously generated datasets.
For the nine-table library schema that is roughly three thousand tokens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings
from app.errors import AppError
from app.generation.heuristic import build_heuristic_plan
from app.generation.reconcile import ReconciledPlan, reconcile_plan
from app.llm.client import LLMClient, TokenUsage
from app.models.plan import GenerationPlan
from app.models.schema import SchemaModel
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "llm" / "prompts" / "generation_plan.md"


def load_system_instruction() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


@dataclass(slots=True)
class PlanningResult:
    """A reconciled plan plus how it was produced."""

    plan: GenerationPlan
    reconciliation: ReconciledPlan
    #: True when the plan came from the heuristic planner rather than Gemini.
    used_fallback: bool
    fallback_reason: str | None = None
    model: str | None = None
    usage: TokenUsage | None = None
    latency_ms: int = 0

    @property
    def corrections(self) -> list:
        return self.reconciliation.corrections


def build_user_prompt(
    schema: SchemaModel, instructions: str, base_rows: int
) -> str:
    """Assemble the request. Compact by construction — only schema metadata."""
    instruction_block = instructions.strip() or (
        "No specific instructions were given. Generate data that is realistic and "
        "representative of a real-world organisation."
    )
    return (
        f"## Schema\n\n"
        f"Source dialect: {schema.source_dialect} (already normalised to PostgreSQL)\n\n"
        f"```json\n{schema.to_compact_json()}\n```\n\n"
        f"## User instructions\n\n"
        f"{instruction_block}\n\n"
        f"## Base row count\n\n"
        f"{base_rows} rows for the main fact tables. Scale every other table "
        f"relative to this so the proportions read like a real organisation.\n\n"
        f"Produce a generation plan covering all {len(schema.tables)} tables and "
        f"every one of their columns."
    )


def plan_generation(
    schema: SchemaModel,
    *,
    instructions: str = "",
    base_rows: int = 1000,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: Tracer | None = None,
    allow_fallback: bool = True,
) -> PlanningResult:
    """Produce a generation plan, falling back to heuristics when Gemini cannot help.

    Args:
        schema: the parsed schema. Only its metadata is sent to the model.
        instructions: the user's natural-language description of the data.
        base_rows: target size for the main fact tables.
        client: an ``LLMClient``. Omit to build the default Gemini client.
        allow_fallback: when True (the default), any Gemini failure degrades to
            the heuristic planner instead of raising. This is what keeps a demo
            alive when credentials expire.

    Raises:
        AppError: only when ``allow_fallback`` is False and the model call fails.
    """
    settings = settings or get_settings()
    tracer = tracer or get_tracer()

    if client is None:
        from app.llm.client import build_client

        client = build_client(settings)

    with tracer.span(
        "generation_planning",
        operation="plan_generation",
        base_rows=base_rows,
        tables=len(schema.tables),
    ) as span:
        raw_plan, used_fallback, reason, model, usage, latency = _obtain_plan(
            schema,
            instructions=instructions,
            base_rows=base_rows,
            client=client,
            settings=settings,
            tracer=tracer,
            allow_fallback=allow_fallback,
        )

        reconciliation = reconcile_plan(
            raw_plan, schema, base_rows=base_rows, settings=settings
        )

        span.update(
            offline_mode=used_fallback,
            model=model,
            violation_count=reconciliation.correction_count,
            row_counts=reconciliation.plan.total_rows,
        )
        if reconciliation.was_corrected:
            span.event(
                "plan_reconciled",
                level="WARNING" if reconciliation.correction_count > 5 else "DEFAULT",
                violation_count=reconciliation.correction_count,
            )

    return PlanningResult(
        plan=reconciliation.plan,
        reconciliation=reconciliation,
        used_fallback=used_fallback,
        fallback_reason=reason,
        model=model,
        usage=usage,
        latency_ms=latency,
    )


def _obtain_plan(
    schema: SchemaModel,
    *,
    instructions: str,
    base_rows: int,
    client: LLMClient,
    settings: Settings,
    tracer: Tracer,
    allow_fallback: bool,
) -> tuple[GenerationPlan, bool, str | None, str | None, TokenUsage | None, int]:
    """Get a raw plan from Gemini, or from heuristics if that is not possible."""
    if not client.available:
        reason = "Vertex AI is not configured; using the built-in heuristic planner."
        if not allow_fallback:
            from app.errors import VertexAuthError

            raise VertexAuthError(
                "Vertex AI is not configured, so a Gemini generation plan cannot be built."
            )
        logger.info(reason)
        return build_heuristic_plan(schema, base_rows), True, reason, None, None, 0

    prompt = build_user_prompt(schema, instructions, base_rows)

    try:
        with tracer.generation(
            "gemini_generation_plan",
            model=client.model_name,
            operation="structured_output",
            temperature=settings.planning_temperature,
        ) as span:
            response = client.structured(
                prompt=prompt,
                response_model=GenerationPlan,
                system_instruction=load_system_instruction(),
                temperature=settings.planning_temperature,
            )
            span.update(
                latency_ms=response.latency_ms,
                **response.usage.as_metadata(),
            )
        return (
            response.value,
            False,
            None,
            response.model,
            response.usage,
            response.latency_ms,
        )

    except AppError as error:
        if not allow_fallback:
            raise
        reason = f"Gemini planning failed ({error.message}); used the heuristic planner."
        logger.warning(reason)
        return build_heuristic_plan(schema, base_rows), True, reason, None, None, 0
