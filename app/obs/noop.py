"""No-op tracer used whenever Langfuse is absent, unreachable, or unconfigured.

Implements the full ``Tracer`` protocol so call sites need no conditionals.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class NoopSpan:
    def update(self, **metadata: Any) -> None:  # noqa: D102
        return None

    def event(self, name: str, *, level: str = "DEFAULT", **metadata: Any) -> None:  # noqa: D102
        return None


class NoopTracer:
    """Does nothing, successfully."""

    @contextmanager
    def trace(self, name: str, **metadata: Any) -> Iterator[NoopSpan]:
        yield NoopSpan()

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[NoopSpan]:
        yield NoopSpan()

    @contextmanager
    def generation(self, name: str, *, model: str, **metadata: Any) -> Iterator[NoopSpan]:
        yield NoopSpan()

    def flush(self) -> None:
        return None
