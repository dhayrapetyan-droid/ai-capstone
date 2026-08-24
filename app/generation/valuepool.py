"""Gemini-generated pools of realistic values.

This is the second structured-output call, and the place where Gemini genuinely
contributes to the *content* of the data rather than only its shape. Faker can
produce a plausible person or address, but it cannot invent a menu that reads
like a real Italian restaurant's, or book titles that sound like books.

The economics matter. Rather than asking for a value per row, we ask once for a
pool of ~150 values per pool key, in a single batched call covering every
``LLM_POOL`` column in the schema, and the generator samples from those pools
across all 1000+ rows. One request, bounded output, and the repetition that real
data has anyway.

If the call fails or Vertex is unavailable, the pools come back empty and the
generator falls back to Faker. Realism degrades; nothing breaks.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.errors import AppError
from app.llm.client import LLMClient
from app.models.plan import GenerationPlan, Strategy
from app.models.schema import SchemaModel
from app.obs.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)

MAX_POOLS_PER_REQUEST = 12


class ValuePool(BaseModel):
    """One named pool of realistic values."""

    key: str
    values: list[str] = Field(default_factory=list)


class ValuePoolResponse(BaseModel):
    pools: list[ValuePool] = Field(default_factory=list)


class PoolRequest(BaseModel):
    """What we need generated, assembled from the plan."""

    key: str
    table: str
    column: str
    semantic_type: str
    description: str
    size: int
    max_length: int | None = None
    user_instruction: str | None = None


def collect_pool_requests(
    plan: GenerationPlan,
    schema: SchemaModel,
    *,
    only_keys: Collection[str] | None = None,
) -> list[PoolRequest]:
    """Find every column that asked for a Gemini-generated pool.

    Columns sharing a ``pool_key`` are requested once and reused.

    ``only_keys`` narrows the result, which an edit needs: re-requesting pools we
    already hold wastes output tokens, and because the list is truncated at
    ``MAX_POOLS_PER_REQUEST`` it could push the *new* key off the end and leave
    the edited column silently without a pool. ``None`` collects everything.
    """
    wanted = None if only_keys is None else {key.lower() for key in only_keys}
    requests: dict[str, PoolRequest] = {}

    for table_plan in plan.tables:
        table = schema.table(table_plan.table)
        if table is None:
            continue
        for column_plan in table_plan.columns:
            if column_plan.strategy is not Strategy.LLM_POOL or not column_plan.pool_key:
                continue
            if column_plan.pool_key in requests:
                continue
            if wanted is not None and column_plan.pool_key.lower() not in wanted:
                continue
            column = table.column(column_plan.column)
            requests[column_plan.pool_key] = PoolRequest(
                key=column_plan.pool_key,
                table=table_plan.table,
                column=column_plan.column,
                semantic_type=column_plan.semantic_type.value,
                description=column_plan.description,
                size=column_plan.pool_size,
                max_length=column.type.max_text_length() if column else None,
                user_instruction=column_plan.user_instruction,
            )

    return list(requests.values())[:MAX_POOLS_PER_REQUEST]


def build_prompt(requests: list[PoolRequest], plan: GenerationPlan) -> str:
    lines = [
        "Generate pools of realistic values for the columns below.",
        "",
        f"Dataset: {plan.dataset_description or 'a synthetic relational dataset'}",
        f"Domain: {plan.domain or 'general'}",
    ]
    if plan.global_notes:
        lines.append(f"Notes: {plan.global_notes}")
    lines.append("")

    for request in requests:
        detail = [
            f"- key: {request.key}",
            f"  column: {request.table}.{request.column} ({request.semantic_type})",
            f"  count: {request.size} distinct values",
        ]
        if request.description:
            detail.append(f"  intent: {request.description}")
        if request.user_instruction:
            detail.append(f"  user asked for: {request.user_instruction}")
        if request.max_length:
            detail.append(f"  maximum length: {request.max_length} characters")
        lines.extend(detail)

    lines.extend(
        [
            "",
            "Rules:",
            "- Values must be plausible, varied, and specific to the domain.",
            "- Do not number them, and do not repeat a value within a pool.",
            "- Respect the maximum length where one is given.",
            "- Return one pool per key, using exactly the keys listed above.",
        ]
    )
    return "\n".join(lines)


def _cache_key(requests: list[PoolRequest], plan: GenerationPlan) -> str:
    payload = "|".join(
        f"{r.key}:{r.semantic_type}:{r.size}:{r.description}" for r in requests
    )
    payload += f"|{plan.domain}|{plan.dataset_description}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


#: Process-wide cache. Regenerating the same dataset in a demo should not pay
#: for the same pools twice.
_CACHE: dict[str, dict[str, list[str]]] = {}


def clear_cache() -> None:
    _CACHE.clear()


def generate_value_pools(
    plan: GenerationPlan,
    schema: SchemaModel,
    *,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: Tracer | None = None,
    use_cache: bool = True,
    only_keys: Collection[str] | None = None,
) -> dict[str, list[str]]:
    """Produce the value pools the plan asked for.

    Returns an empty mapping when there is nothing to generate, or when Gemini is
    unavailable — the generator then falls back to Faker for those columns.

    ``only_keys`` restricts the request to specific pool keys; see
    :func:`collect_pool_requests`.
    """
    settings = settings or get_settings()
    tracer = tracer or get_tracer()

    requests = collect_pool_requests(plan, schema, only_keys=only_keys)
    if not requests:
        return {}

    key = _cache_key(requests, plan)
    if use_cache and key in _CACHE:
        logger.debug("Value pools served from cache")
        return _CACHE[key]

    if client is None:
        from app.llm.client import build_client

        client = build_client(settings)

    if not client.available:
        logger.info("Vertex AI unavailable; columns needing value pools will use Faker.")
        return {}

    try:
        with tracer.generation(
            "gemini_value_pools",
            model=client.model_name,
            operation="structured_output",
            column_count=len(requests),
        ) as span:
            response = client.structured(
                prompt=build_prompt(requests, plan),
                response_model=ValuePoolResponse,
                system_instruction=(
                    "You generate realistic sample values for synthetic datasets. "
                    "Return only the requested pools, as JSON."
                ),
                temperature=settings.default_temperature,
            )
            span.update(latency_ms=response.latency_ms, **response.usage.as_metadata())
    except AppError as error:
        logger.warning("Value-pool generation failed (%s); falling back to Faker.", error)
        return {}

    wanted = {request.key: request for request in requests}
    pools: dict[str, list[str]] = {}

    for pool in response.value.pools:
        request = wanted.get(pool.key)
        if request is None:
            continue
        seen: set[str] = set()
        cleaned: list[str] = []
        for value in pool.values:
            text = value.strip()
            if not text or text in seen:
                continue
            if request.max_length:
                text = text[: request.max_length]
            seen.add(text)
            cleaned.append(text)
        if cleaned:
            pools[pool.key] = cleaned

    missing = sorted(set(wanted) - set(pools))
    if missing:
        logger.info("Gemini returned no values for pool(s): %s", ", ".join(missing))

    if use_cache:
        _CACHE[key] = pools
    return pools
