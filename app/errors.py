"""User-facing error hierarchy.

Every error raised deliberately by this application carries three things:

``message``  one sentence the user reads in the UI
``detail``   optional technical context, shown only inside a collapsed expander
``hint``     optional suggested next action

The Streamlit layer renders ``message`` and ``hint`` directly and never shows a
traceback. Anything that escapes as a bare ``Exception`` is a bug; the UI logs it
and shows a generic message instead.
"""

from __future__ import annotations


class AppError(Exception):
    """Base class for every expected, user-presentable failure."""

    #: Fallback used when a subclass is raised without an explicit hint.
    default_hint: str | None = None

    def __init__(
        self,
        message: str,
        *,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.hint = hint or self.default_hint

    def __str__(self) -> str:
        return self.message


# --------------------------------------------------------------------------- #
# DDL parsing / schema modelling
# --------------------------------------------------------------------------- #


class DdlParseError(AppError):
    """The uploaded file could not be parsed as SQL DDL."""

    default_hint = (
        "Check the file for syntax errors. The parser accepts PostgreSQL and MySQL "
        "CREATE TABLE / ALTER TABLE statements."
    )


class UnsupportedSqlConstructError(AppError):
    """A construct was recognised but cannot be represented in the schema model."""

    default_hint = "Remove or simplify the construct, then upload the schema again."


class CyclicDependencyError(AppError):
    """Foreign keys form a cycle that cannot be broken safely."""

    default_hint = (
        "Make at least one foreign key in the cycle nullable so rows can be inserted "
        "first and linked afterwards."
    )


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


class PlanValidationError(AppError):
    """Gemini returned a generation or edit plan that does not fit the schema."""

    default_hint = "Try generating again, optionally with a lower temperature."


class GenerationValidationError(AppError):
    """Generated data still violates schema constraints after all repair passes."""

    default_hint = (
        "Try again with a different seed or fewer rows. If it persists, the schema may "
        "contain constraints that cannot all be satisfied at once."
    )


class InvalidEditError(AppError):
    """A natural-language edit request cannot be applied safely."""

    default_hint = (
        "Rephrase the instruction. Edits cannot change primary keys, foreign keys, or "
        "unique columns."
    )


# --------------------------------------------------------------------------- #
# Infrastructure / external services
# --------------------------------------------------------------------------- #


class VertexAuthError(AppError):
    """Vertex AI credentials are missing or invalid."""

    default_hint = (
        "Run `gcloud auth application-default login` and set GOOGLE_CLOUD_PROJECT, "
        "or continue in offline mode."
    )


class LLMError(AppError):
    """A Gemini call failed, timed out, or returned something unusable."""

    default_hint = (
        "Try again. If it keeps happening, switch to offline mode to continue "
        "without model assistance."
    )


class DatabaseError(AppError):
    """PostgreSQL is unreachable or rejected an operation."""

    default_hint = "Check that the database container is running: `docker compose ps`."


class UnsafeSqlError(AppError):
    """Generated SQL failed the read-only safety guard."""

    default_hint = "Only read-only SELECT queries against the selected dataset are allowed."


class ExportError(AppError):
    """CSV or ZIP export failed."""
