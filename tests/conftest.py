from __future__ import annotations

import logging
import os

import pytest

from scout import log as scout_log
from scout.config import Settings

# Variables from the developer's shell that must never reach a test.
_ENV_PREFIXES = ("LANGSMITH_", "LANGCHAIN_", "ADZUNA_", "GEMINI_", "GOOGLE_", "GROQ_")


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch):
    """Tests see no real keys, no LangSmith tracing and no threshold overrides from the shell.

    Real environment variables override .env (pydantic-settings rule), so without this a
    developer's exported key would leak into tests and, in a failing assertion, be printed.
    """
    settings_names = {name.upper() for name in Settings.model_fields}
    for key in list(os.environ):
        if key.upper() in settings_names or key.upper().startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _restore_logging():
    """configure_logging() replaces the root handlers; put them back after each test."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers, root.level = handlers, level
    logging.captureWarnings(False)
    scout_log._known_secrets.clear()


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings that ignore the developer's .env and only write under tmp_path."""
    return Settings(
        _env_file=None,
        adzuna_app_id=None,
        adzuna_app_key=None,
        gemini_api_key=None,
        groq_api_key=None,
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        jobs_source="offline",  # never the live API in tests
        offline_dir=tmp_path / "recordings",  # empty unless a test writes recordings
    )
