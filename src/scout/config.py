"""Configuration: secrets from .env plus every tunable number the agent uses.

Secrets are optional at load time and checked by the component that needs
them (`settings.require(...)`). That way `scout graph` works without keys and
the offline tests never need a .env file.
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from scout.errors import ConfigError
from scout.models import RunPolicy

log = logging.getLogger(__name__)

# src/scout/config.py -> repo root. Assumes an editable install (`pip install -e .`, as in the
# README); a regular install would point inside the virtualenv instead.
REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET_FIELDS = ("adzuna_app_id", "adzuna_app_key", "gemini_api_key", "groq_api_key", "langsmith_api_key")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",  # anchored to the repo, so `scout` works from any folder
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,  # validation errors must never echo secret values
    )

    # --- Secrets (real environment variables override .env) ---
    adzuna_app_id: SecretStr | None = None
    adzuna_app_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    # --- Where postings come from: the live API, or responses recorded earlier ---
    jobs_source: Literal["adzuna", "offline"] = "adzuna"
    offline_dir: Path = REPO_ROOT / ".cache" / "recordings"

    # --- Models per role (free tiers; see docs/decision-log.md D21) ---
    gemini_fast_model: str = "gemini-3.5-flash-lite"  # assess, plan, broaden, extract
    gemini_brief_model: str = "gemini-3.8-flash"  # the brief's last resort: slow with structured output (D87)
    groq_reason_model: str = "openai/gpt-oss-120b"  # fallback for assess/plan/brief
    groq_extract_model: str = "openai/gpt-oss-20b"  # fallback for extraction (separate quota)
    gemini_rpm: float = Field(default=10, gt=0)  # client-side limit, below the free tier
    groq_rpm: float = Field(default=8, gt=0)
    groq_tpm: float = Field(default=8000, gt=0)  # Groq free tier: tokens per minute, per model
    llm_timeout_s: float = Field(default=60, gt=0)
    llm_cache: bool = False  # development only: replay identical LLM calls from SQLite

    # --- Optional LangSmith tracing (sends prompts and postings to LangSmith when on) ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "talent-market-scout"

    # --- Agent policy: copied into each run's state as RunPolicy (defaults kept equal by a test) ---
    max_clarification_rounds: int = Field(default=2, ge=0, le=3)
    max_queries: int = Field(default=3, ge=1, le=5)
    max_days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=150, ge=10, le=500)
    min_relevant_postings: int = Field(default=30, ge=1)
    max_broaden_attempts: int = Field(default=2, ge=0, le=2)  # at most two, then the brief says it
    broaden_days_old: int = Field(default=60, ge=1, le=90)
    broaden_max_calls: int = Field(default=2, ge=1, le=4)
    first_search_max_calls: int = Field(default=3, ge=1, le=10)
    batch_size: int = Field(default=20, ge=1, le=50)
    max_concurrency: int = Field(default=2, ge=1, le=8)
    min_disclosed_salaries: int = Field(default=3, ge=1)
    max_brief_attempts: int = Field(default=2, ge=1, le=3)
    adzuna_max_calls_per_run: int = Field(default=8, ge=1)
    adzuna_min_interval_s: float = Field(default=2.5, ge=0)

    # --- Local files (all git-ignored) ---
    cache_dir: Path = REPO_ROOT / ".cache"
    runs_dir: Path = REPO_ROOT / "runs"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def checkpoint_db(self) -> Path:
        return self.cache_dir / "checkpoints.sqlite"

    @property
    def preferences_db(self) -> Path:
        """The LangGraph Store's file: what is remembered about the user across runs (D93)."""
        return self.cache_dir / "preferences.sqlite"

    @property
    def llm_cache_db(self) -> Path:
        return self.cache_dir / "llm_cache.sqlite"

    def has(self, field: str) -> bool:
        """True if a secret is set to a non-empty value."""
        value = getattr(self, field)
        return value is not None and bool(value.get_secret_value())

    def require(self, *fields: str) -> None:
        """Raise a friendly ConfigError naming any missing secrets."""
        missing = [f.upper() for f in fields if not self.has(f)]
        if missing:
            raise ConfigError(f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in.")

    def secret_values(self) -> list[str]:
        """Every configured secret value, so logging can redact them."""
        return [getattr(self, f).get_secret_value() for f in SECRET_FIELDS if self.has(f)]

    def run_policy(self) -> RunPolicy:
        """The thresholds for one run, validated again by RunPolicy's own bounds."""
        return RunPolicy.model_validate({name: getattr(self, name) for name in RunPolicy.model_fields})

    def export_tracing_env(self, environ: MutableMapping[str, str] = os.environ) -> bool:
        """LangSmith reads only real environment variables, and pydantic-settings does not
        export .env values (verified), so copy them over when tracing is switched on."""
        if not self.langsmith_tracing:
            return False
        if not self.has("langsmith_api_key"):
            log.warning("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is missing; tracing stays off.")
            return False
        environ["LANGSMITH_TRACING"] = "true"
        environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.get_secret_value()
        environ["LANGSMITH_PROJECT"] = self.langsmith_project
        return True


def load_settings(**overrides: Any) -> Settings:
    """Load settings, turning validation errors into one readable ConfigError.

    `overrides` are passed to Settings (tests use `_env_file=None` to ignore
    the developer's .env). Error messages contain field names only, never values.
    """
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']).upper()}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"Invalid configuration: {problems}") from None
