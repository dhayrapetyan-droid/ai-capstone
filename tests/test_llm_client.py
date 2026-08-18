"""LLM client facade: the protocol contract, error mapping, and offline safety."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.config import Settings
from app.errors import LLMError, VertexAuthError
from app.llm.client import GeminiClient, LLMClient, TokenUsage, _looks_like_auth_failure
from app.llm.fake import FakeLLMClient


class Answer(BaseModel):
    text: str
    score: int = 0


# --------------------------------------------------------------------------- #
# Protocol conformance
# --------------------------------------------------------------------------- #


def test_both_implementations_satisfy_the_protocol() -> None:
    assert isinstance(FakeLLMClient(), LLMClient)
    assert isinstance(
        GeminiClient(Settings(postgres_password="x", postgres_ro_password="x")), LLMClient
    )


def test_an_unconfigured_gemini_client_reports_itself_unavailable() -> None:
    """The app must be able to ask before it calls, so offline mode can engage."""
    client = GeminiClient(
        Settings(
            google_cloud_project=None, postgres_password="x", postgres_ro_password="x"
        )
    )
    assert not client.available


def test_a_configured_client_reports_itself_available() -> None:
    client = GeminiClient(
        Settings(
            google_cloud_project="some-project",
            postgres_password="x",
            postgres_ro_password="x",
        )
    )
    assert client.available
    assert client.model_name == "gemini-2.5-flash"


def test_constructing_a_client_makes_no_network_call() -> None:
    """Importing and building the client must never break app startup."""
    GeminiClient(
        Settings(
            google_cloud_project="some-project",
            postgres_password="x",
            postgres_ro_password="x",
        )
    )


def test_calling_without_a_project_raises_a_friendly_auth_error() -> None:
    client = GeminiClient(
        Settings(
            google_cloud_project=None, postgres_password="x", postgres_ro_password="x"
        )
    )
    with pytest.raises(VertexAuthError) as excinfo:
        client.structured(prompt="hello", response_model=Answer)
    assert "gcloud auth" in excinfo.value.hint


# --------------------------------------------------------------------------- #
# Error classification
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "message",
    [
        "Could not automatically determine credentials",
        "401 Unauthenticated",
        "403 Permission denied on resource",
        "Reauthentication is needed",
    ],
)
def test_auth_failures_are_recognised(message: str) -> None:
    assert _looks_like_auth_failure(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    ["429 quota exceeded", "deadline exceeded", "internal server error"],
)
def test_other_failures_are_not_treated_as_auth_problems(message: str) -> None:
    assert not _looks_like_auth_failure(RuntimeError(message))


# --------------------------------------------------------------------------- #
# The fake
# --------------------------------------------------------------------------- #


def test_the_fake_returns_configured_structured_responses() -> None:
    client = FakeLLMClient(responses={"Answer": Answer(text="hi", score=3)})

    response = client.structured(prompt="q", response_model=Answer)

    assert response.value.text == "hi"
    assert response.model == "fake-gemini"
    assert response.usage.total_tokens == 300


def test_the_fake_accepts_a_callable_so_tests_can_react_to_the_prompt() -> None:
    client = FakeLLMClient(
        responses={"Answer": lambda prompt: Answer(text=prompt.upper())}
    )
    assert client.structured(prompt="abc", response_model=Answer).value.text == "ABC"


def test_the_fake_coerces_plain_dicts() -> None:
    client = FakeLLMClient(responses={"Answer": {"text": "coerced", "score": 1}})
    assert client.structured(prompt="q", response_model=Answer).value.score == 1


def test_the_fake_records_every_request() -> None:
    client = FakeLLMClient(responses={"Answer": Answer(text="x")})

    client.structured(
        prompt="the prompt",
        response_model=Answer,
        system_instruction="be brief",
        temperature=0.2,
    )

    call = client.calls[-1]
    assert call.kind == "structured"
    assert call.prompt == "the prompt"
    assert call.system_instruction == "be brief"
    assert call.temperature == 0.2
    assert call.response_model == "Answer"


def test_an_unconfigured_response_model_fails_loudly() -> None:
    with pytest.raises(LLMError, match="no response configured"):
        FakeLLMClient().structured(prompt="q", response_model=Answer)


def test_the_fake_can_simulate_failure() -> None:
    client = FakeLLMClient(
        responses={"Answer": Answer(text="never returned")},
        error=LLMError("simulated outage"),
    )
    with pytest.raises(LLMError, match="simulated outage"):
        client.structured(prompt="q", response_model=Answer)


def test_the_fake_streams_chunks() -> None:
    client = FakeLLMClient(stream_chunks=["Hello", ", ", "world"])
    assert "".join(client.stream(prompt="q")) == "Hello, world"
    assert client.calls[-1].kind == "stream"


def test_the_fake_generates_plain_text() -> None:
    client = FakeLLMClient(text_response="plain")
    assert client.generate(prompt="q").value == "plain"


def test_last_prompt_helper_requires_a_call() -> None:
    client = FakeLLMClient()
    with pytest.raises(AssertionError):
        _ = client.last_prompt


# --------------------------------------------------------------------------- #
# Usage
# --------------------------------------------------------------------------- #


def test_token_usage_metadata_shape() -> None:
    usage = TokenUsage(prompt_tokens=10, output_tokens=20, total_tokens=30)
    assert usage.as_metadata() == {
        "prompt_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_usage_metadata_keys_are_traceable() -> None:
    """Every key must survive the tracer's redaction allowlist."""
    from app.obs.tracing import SAFE_METADATA_KEYS

    assert set(TokenUsage().as_metadata()) <= SAFE_METADATA_KEYS
