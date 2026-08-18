"""The single seam between this application and Gemini.

``google.genai`` is imported *only* in this module. Everything else depends on
the :class:`LLMClient` protocol, which is what makes the entire test suite
runnable offline: tests inject :class:`app.llm.fake.FakeLLMClient` rather than
patching the SDK.

Three capabilities, each used where it genuinely fits:

``structured``  JSON matching a Pydantic model — generation plans, value pools,
                edit plans, visualization specs.
``stream``      incremental text — the conversational answer in Talk-to-your-data.
``generate``    plain, non-streamed text, for short summaries.

Function calling arrives in M7 and will be added here as a fourth method.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.errors import LLMError, VertexAuthError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TokenUsage:
    """Token counts for one call. Zeros when the backend does not report them."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def as_metadata(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class LLMResponse[T]:
    """A model response plus everything the tracer wants to record."""

    value: T
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0
    #: How many times the call had to be retried before it validated.
    attempts: int = 1


@runtime_checkable
class LLMClient(Protocol):
    """Everything the application is allowed to ask of a language model."""

    @property
    def model_name(self) -> str: ...

    @property
    def available(self) -> bool:
        """False when the client cannot make calls (no credentials, offline mode)."""
        ...

    def structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[T]: ...

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[str]: ...

    def stream(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]: ...


#: Substrings that identify an authentication or permission failure, so the user
#: gets the "run gcloud auth" hint instead of a generic API error.
_AUTH_MARKERS = (
    "default credentials",
    "could not automatically determine credentials",
    "unauthenticated",
    "permission denied",
    "403",
    "401",
    "reauthentication",
    "invalid_grant",
)


def _looks_like_auth_failure(error: Exception) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _AUTH_MARKERS)


class GeminiClient:
    """Gemini on Vertex AI, via Application Default Credentials.

    The client is constructed lazily so that importing this module — which the
    Streamlit app does at startup — never fails because credentials are absent.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Any | None = None
        self._model = self._settings.gemini_model

    # ------------------------------------------------------------- plumbing --

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def available(self) -> bool:
        return self._settings.vertex_configured

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        if not self._settings.vertex_configured:
            raise VertexAuthError(
                "Vertex AI is not configured, so Gemini features are unavailable.",
                detail="GOOGLE_CLOUD_PROJECT is not set.",
            )

        try:
            from google import genai

            self._client = genai.Client(
                vertexai=True,
                project=self._settings.google_cloud_project,
                location=self._settings.google_cloud_location,
            )
        except Exception as exc:  # noqa: BLE001 - surface as a friendly error
            if _looks_like_auth_failure(exc):
                raise VertexAuthError(
                    "Could not authenticate with Vertex AI.",
                    detail=str(exc),
                ) from exc
            raise LLMError(
                "Could not initialise the Vertex AI client.",
                detail=str(exc),
            ) from exc

        return self._client

    def _config(
        self,
        *,
        system_instruction: str | None,
        temperature: float | None,
        max_output_tokens: int | None,
        response_model: type[BaseModel] | None = None,
    ) -> Any:
        from google.genai import types

        kwargs: dict[str, Any] = {
            "temperature": (
                temperature if temperature is not None else self._settings.default_temperature
            ),
            "max_output_tokens": max_output_tokens or self._settings.max_output_tokens,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if response_model is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = response_model
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _usage(response: Any) -> TokenUsage:
        metadata = getattr(response, "usage_metadata", None)
        if metadata is None:
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=getattr(metadata, "prompt_token_count", 0) or 0,
            output_tokens=getattr(metadata, "candidates_token_count", 0) or 0,
            total_tokens=getattr(metadata, "total_token_count", 0) or 0,
        )

    def _call(self, *, contents: str, config: Any) -> Any:
        client = self._ensure_client()
        try:
            return client.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except Exception as exc:  # noqa: BLE001
            if _looks_like_auth_failure(exc):
                raise VertexAuthError(
                    "Vertex AI rejected the request because of credentials.",
                    detail=str(exc),
                ) from exc
            raise LLMError(
                f"The Gemini request failed ({type(exc).__name__}).",
                detail=str(exc),
            ) from exc

    # -------------------------------------------------------------- public --

    def structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[T]:
        """Ask for JSON conforming to ``response_model``.

        On a validation failure the call is retried once with the validation
        error appended, which fixes the common case of a single malformed field
        without paying for a whole new conversation.
        """
        config = self._config(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_model=response_model,
        )

        attempt_prompt = prompt
        last_error: ValidationError | ValueError | None = None
        started = time.perf_counter()

        for attempt in (1, 2):
            response = self._call(contents=attempt_prompt, config=config)
            try:
                value = self._parse(response, response_model)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Structured output failed validation on attempt %d: %s", attempt, exc
                )
                attempt_prompt = (
                    f"{prompt}\n\n"
                    f"Your previous response was rejected by schema validation:\n"
                    f"{str(exc)[:2000]}\n\n"
                    f"Return corrected JSON that satisfies the schema exactly."
                )
                continue

            return LLMResponse(
                value=value,
                model=self._model,
                usage=self._usage(response),
                latency_ms=int((time.perf_counter() - started) * 1000),
                attempts=attempt,
            )

        raise LLMError(
            "Gemini returned a response that did not match the expected structure.",
            detail=str(last_error)[:2000] if last_error else None,
            hint="Try again, optionally with a lower temperature.",
        )

    @staticmethod
    def _parse[T: BaseModel](response: Any, response_model: type[T]) -> T:
        """Prefer the SDK's parsed object; fall back to the raw JSON text."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_model):
            return parsed

        text = getattr(response, "text", None)
        if not text:
            raise ValueError("the response contained no text to parse")
        return response_model.model_validate(json.loads(text))

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse[str]:
        started = time.perf_counter()
        response = self._call(
            contents=prompt,
            config=self._config(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        return LLMResponse(
            value=response.text or "",
            model=self._model,
            usage=self._usage(response),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    def stream(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield text chunks as they arrive, for incremental rendering."""
        client = self._ensure_client()
        config = self._config(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        try:
            for chunk in client.models.generate_content_stream(
                model=self._model, contents=prompt, config=config
            ):
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except Exception as exc:  # noqa: BLE001
            if _looks_like_auth_failure(exc):
                raise VertexAuthError(
                    "Vertex AI rejected the request because of credentials.",
                    detail=str(exc),
                ) from exc
            raise LLMError(
                f"The streaming Gemini request failed ({type(exc).__name__}).",
                detail=str(exc),
            ) from exc


def build_client(settings: Settings | None = None) -> GeminiClient:
    """Construct the default client. Cheap — no network call happens here."""
    return GeminiClient(settings)
