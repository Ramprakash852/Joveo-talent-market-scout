"""Error types the agent raises on purpose.

Nodes catch these and record them in state so a run can degrade gracefully
(for example, finish the brief with the postings it already has). Any error
that reaches the CLI, ours or unexpected, is printed as one redacted line with
an exit code. The full traceback is only logged (redacted) at LOG_LEVEL=DEBUG.
"""

from __future__ import annotations


class ScoutError(Exception):
    """Base class for every error the agent raises deliberately."""

    exit_code: int = 1


class ConfigError(ScoutError):
    """Missing or invalid configuration, e.g. no API key in .env."""

    exit_code = 2


class ThreadNotFoundError(ScoutError):
    """`scout resume` was given a thread id with no saved checkpoint."""

    exit_code = 2


class JobSourceError(ScoutError):
    """Base class for jobs-API failures.

    `fatal` means "stop fetching for the rest of this run": retrying or
    broadening the search cannot help (bad credentials, quota used up).
    """

    fatal: bool = False


class JobSourceAuthError(JobSourceError):
    """Credentials rejected (Adzuna answers 401, 403 or 410)."""

    fatal = True


class JobSourceQuotaError(JobSourceError):
    """Rate limit or call budget exhausted (HTTP 429, or our own per-run budget)."""

    fatal = True


class JobSourceBadRequest(JobSourceError):
    """The API rejected our parameters (400) or the market does not exist (404)."""


class JobSourceUnavailable(JobSourceError):
    """Timeouts, connection errors or 5xx responses that persisted after retries."""


class LLMUnavailableError(ScoutError):
    """Every model in a role's chain failed with an API, network or quota error."""


class LLMOutputError(ScoutError):
    """Models answered, but never with output matching the schema, even after one repair round."""
