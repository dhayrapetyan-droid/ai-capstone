"""Environment-driven application configuration.

Everything is optional with a working default so the app boots with no ``.env`` at
all — that is an M0 acceptance criterion and it is what makes offline mode possible.
Callers ask the ``Settings`` object what is *available* (``vertex_configured``,
``langfuse_configured``) rather than assuming credentials exist.

Secrets live only on this object. They are never logged and never attached to a
trace; see ``app.obs.tracing`` for the redaction allowlist.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ----------------------------------------------------------------- GCP --
    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_model: str = "gemini-2.0-flash"

    # Default sampling settings. The UI overrides temperature per request;
    # SQL generation and edit planning pin their own low temperature.
    default_temperature: float = Field(0.7, ge=0.0, le=2.0)
    planning_temperature: float = Field(0.4, ge=0.0, le=2.0)
    precise_temperature: float = Field(0.1, ge=0.0, le=2.0)
    # A nine-table generation plan runs to roughly 12k output tokens, so the
    # default is set well clear of truncation rather than at the SDK minimum.
    max_output_tokens: int = Field(32768, ge=256)

    # ------------------------------------------------------------ Postgres --
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "appdb"
    postgres_user: str = "app_rw"
    postgres_password: SecretStr = SecretStr("app_rw_password")
    # Read-only role used exclusively by the Talk-to-your-data SQL executor.
    postgres_ro_user: str = "app_ro"
    postgres_ro_password: SecretStr = SecretStr("app_ro_password")

    # ------------------------------------------------------------ Langfuse --
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "http://localhost:3000"

    # --------------------------------------------------------- Application --
    app_env: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"
    # Generation guardrails. Gemini proposes per-table row counts; these clamp them.
    default_base_rows: int = Field(1000, ge=1)
    max_rows_per_table: int = Field(50_000, ge=1)
    min_rows_per_table: int = Field(1, ge=1)
    max_tables: int = Field(30, ge=1)
    preview_row_limit: int = Field(200, ge=1)
    random_seed: int = 42

    # --------------------------------------------------------- SQL safety ---
    sql_max_rows: int = Field(5_000, ge=1)
    sql_timeout_seconds: int = Field(15, ge=1)
    max_tool_turns: int = Field(5, ge=1)
    # Rows of a query result handed back to Gemini for summarisation.
    llm_result_row_limit: int = Field(50, ge=1)

    # ------------------------------------------------------------ Derived ---

    @computed_field  # type: ignore[prop-decorator]
    @property
    def vertex_configured(self) -> bool:
        """True when a Vertex project is set. Credentials come from ADC."""
        return bool(self.google_cloud_project)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def langfuse_configured(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def database_url(self, *, readonly: bool = False) -> str:
        """SQLAlchemy URL. Never log the result — it contains a password."""
        user = self.postgres_ro_user if readonly else self.postgres_user
        password = self.postgres_ro_password if readonly else self.postgres_password
        return (
            f"postgresql+psycopg://{user}:{password.get_secret_value()}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def safe_summary(self) -> dict[str, object]:
        """Non-secret configuration, safe to log or attach to a trace."""
        return {
            "app_env": self.app_env,
            "gemini_model": self.gemini_model,
            "google_cloud_location": self.google_cloud_location,
            "vertex_configured": self.vertex_configured,
            "langfuse_configured": self.langfuse_configured,
            "postgres_host": self.postgres_host,
            "postgres_db": self.postgres_db,
            "default_base_rows": self.default_base_rows,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
