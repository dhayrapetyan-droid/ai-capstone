"""Observability facade.

The rest of the application depends only on the ``Tracer`` protocol below. Langfuse
is imported lazily and only inside ``LangfuseTracer``, so an unconfigured or
unreachable Langfuse can never stop the app from booting — ``get_tracer()`` simply
returns ``NoopTracer``.

Redaction: only keys in ``SAFE_METADATA_KEYS`` are forwarded. Everything else is
dropped rather than truncated, so a password can never reach a trace payload even
if a caller passes one by mistake.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# Explicit allowlist. Anything not named here never leaves the process.
SAFE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "dataset_id",
        "schema_name",
        "operation",
        "status",
        "model",
        "temperature",
        "table",
        "table_name",
        "tables",
        "row_count",
        "row_counts",
        "base_rows",
        "column",
        "column_count",
        "violation_count",
        "violations",
        "repair_passes",
        "duration_ms",
        "latency_ms",
        "source_dialect",
        "source_filename",
        "warning_count",
        "tool_name",
        "tool_turns",
        "sql",
        "sql_guard_layer",
        "rejection_reason",
        "chart_type",
        "error_type",
        "error_message",
        "prompt_tokens",
        "output_tokens",
        "total_tokens",
        "cycle_count",
        "deferred_fks",
        "offline_mode",
    }
)


def redact(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only allowlisted keys. Unknown keys are dropped, not masked."""
    if not metadata:
        return {}
    return {k: v for k, v in metadata.items() if k in SAFE_METADATA_KEYS}


@runtime_checkable
class Span(Protocol):
    """A unit of work inside a trace."""

    def update(self, **metadata: Any) -> None: ...
    def event(self, name: str, *, level: str = "DEFAULT", **metadata: Any) -> None: ...


@runtime_checkable
class Tracer(Protocol):
    """Everything the application is allowed to ask of an observability backend."""

    @contextmanager
    def trace(self, name: str, **metadata: Any) -> Iterator[Span]: ...

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[Span]: ...

    @contextmanager
    def generation(
        self, name: str, *, model: str, **metadata: Any
    ) -> Iterator[Span]: ...

    def flush(self) -> None: ...


def get_tracer() -> Tracer:
    """Return a real tracer when Langfuse is configured and importable, else a no-op.

    Any failure here is logged once at WARNING and degraded to ``NoopTracer``.
    Observability must never be able to break the application.
    """
    from app.config import get_settings
    from app.obs.noop import NoopTracer

    settings = get_settings()
    if not settings.langfuse_configured:
        logger.info("Langfuse not configured; tracing disabled.")
        return NoopTracer()

    try:
        from app.obs.langfuse_tracer import LangfuseTracer

        return LangfuseTracer(settings)
    except Exception as exc:  # noqa: BLE001 - deliberately broad; never fail startup
        logger.warning("Langfuse unavailable (%s); tracing disabled.", exc)
        return NoopTracer()
