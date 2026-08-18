"""An in-memory LLMClient for tests and offline development.

Because every consumer takes an ``LLMClient`` by constructor injection, no test
ever needs to patch ``google.genai``. A fake is configured with the responses it
should return and records the prompts it was given, so tests can assert on what
the application actually asked for.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.errors import LLMError
from app.llm.client import LLMResponse, TokenUsage


@dataclass
class RecordedCall:
    """One request the application made, captured for assertions."""

    kind: str  # "structured" | "generate" | "stream"
    prompt: str
    system_instruction: str | None = None
    temperature: float | None = None
    response_model: str | None = None


@dataclass
class FakeLLMClient:
    """Returns pre-programmed responses and records every request.

    ``responses`` maps a Pydantic model name to either a ready instance or a
    callable taking the prompt and returning one. A callable lets a test react to
    the prompt — for example, returning a plan whose tables match whichever schema
    was described.
    """

    responses: dict[str, Any] = field(default_factory=dict)
    text_response: str = "A fake answer."
    stream_chunks: list[str] = field(default_factory=lambda: ["A ", "fake ", "answer."])
    model: str = "fake-gemini"
    is_available: bool = True
    #: Set to raise from every call, to exercise error handling.
    error: Exception | None = None
    calls: list[RecordedCall] = field(default_factory=list)

    # ------------------------------------------------------------- protocol --

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def available(self) -> bool:
        return self.is_available

    def structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[T]:
        self.calls.append(
            RecordedCall(
                kind="structured",
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                response_model=response_model.__name__,
            )
        )
        self._maybe_raise()

        configured = self.responses.get(response_model.__name__)
        if configured is None:
            raise LLMError(
                f"FakeLLMClient has no response configured for "
                f"{response_model.__name__}.",
                detail=f"Configured: {sorted(self.responses)}",
            )

        value = configured(prompt) if isinstance(configured, Callable) else configured
        if not isinstance(value, response_model):
            value = response_model.model_validate(value)

        return LLMResponse(
            value=value,
            model=self.model,
            usage=TokenUsage(prompt_tokens=100, output_tokens=200, total_tokens=300),
            latency_ms=1,
        )

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[str]:
        self.calls.append(
            RecordedCall(
                kind="generate",
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
            )
        )
        self._maybe_raise()
        return LLMResponse(
            value=self.text_response,
            model=self.model,
            usage=TokenUsage(prompt_tokens=50, output_tokens=20, total_tokens=70),
            latency_ms=1,
        )

    def stream(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]:
        self.calls.append(
            RecordedCall(
                kind="stream",
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
            )
        )
        self._maybe_raise()
        yield from self.stream_chunks

    # -------------------------------------------------------------- helpers --

    def _maybe_raise(self) -> None:
        if self.error is not None:
            raise self.error

    @property
    def last_prompt(self) -> str:
        if not self.calls:
            raise AssertionError("no calls were recorded")
        return self.calls[-1].prompt

    def prompts_for(self, model_name: str) -> list[str]:
        return [c.prompt for c in self.calls if c.response_model == model_name]


class UnavailableLLMClient(FakeLLMClient):
    """A client that reports itself unavailable, as in offline mode."""

    def __init__(self) -> None:
        super().__init__(is_available=False)
