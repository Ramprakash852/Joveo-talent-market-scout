from __future__ import annotations

import pytest

from scout.config import Settings, load_settings
from scout.errors import ConfigError
from scout.models import RunPolicy


def test_missing_secret_gives_a_friendly_error_naming_the_variable(settings):
    with pytest.raises(ConfigError, match="ADZUNA_APP_KEY"):
        settings.require("adzuna_app_key")


def test_empty_secret_counts_as_missing():
    s = Settings(_env_file=None, gemini_api_key="")
    assert not s.has("gemini_api_key")


def test_validation_errors_never_echo_secret_values():
    secret = "super-secret-value-123"
    with pytest.raises(ConfigError) as err:
        load_settings(_env_file=None, gemini_api_key=secret, batch_size=0)
    assert "BATCH_SIZE" in str(err.value)
    assert secret not in str(err.value)


def test_secrets_are_hidden_in_repr_but_available_for_redaction():
    s = Settings(_env_file=None, groq_api_key="gsk_abcdef123456")
    assert "gsk_abcdef123456" not in repr(s)
    assert s.secret_values() == ["gsk_abcdef123456"]


def test_broaden_attempts_cannot_exceed_the_assessment_limit():
    with pytest.raises(ConfigError, match="MAX_BROADEN_ATTEMPTS"):
        load_settings(_env_file=None, max_broaden_attempts=3)


def test_run_policy_copies_the_thresholds(settings):
    policy = settings.run_policy()
    assert policy.min_relevant_postings == settings.min_relevant_postings
    assert policy.max_broaden_attempts == settings.max_broaden_attempts


def test_policy_defaults_match_settings_defaults():
    # RunPolicy and Settings both declare the thresholds; this keeps them from drifting apart.
    assert Settings(_env_file=None).run_policy() == RunPolicy()


def test_tracing_env_is_exported_only_when_switched_on():
    environ: dict[str, str] = {}
    assert Settings(_env_file=None, langsmith_api_key="lsv2_test").export_tracing_env(environ) is False
    assert environ == {}
    on = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="lsv2_test")
    assert on.export_tracing_env(environ) is True
    assert environ["LANGSMITH_TRACING"] == "true" and environ["LANGSMITH_API_KEY"] == "lsv2_test"


def test_tracing_without_a_key_stays_off():
    environ: dict[str, str] = {}
    assert Settings(_env_file=None, langsmith_tracing=True).export_tracing_env(environ) is False
    assert environ == {}


def test_langsmith_key_is_redacted_like_the_others():
    assert "lsv2_secret" in Settings(_env_file=None, langsmith_api_key="lsv2_secret").secret_values()
