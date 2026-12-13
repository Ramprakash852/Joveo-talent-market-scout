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

    `fatal` means "stop fetching for the rest of this run": more calls would only
    spend quota (bad credentials, quota used up, an outage that survived a retry,
    an unknown market or an answer we do not understand). It is the default: only a
    problem with one query (Adzuna rejects its parameters, HTTP 400) is not fatal.
    """

    fatal: bool = True


class JobSourceAuthError(JobSourceError):
    """Credentials rejected (Adzuna answers 401, 403 or 410)."""


class JobSourceQuotaError(JobSourceError):
    """Rate limit or call budget exhausted (HTTP 429, or our own per-run budget)."""


class JobSourceBadRequest(JobSourceError):
    """The API rejected this query's parameters (HTTP 400). Not fatal: the next query may work."""

    fatal = False


class JobSourceUnavailable(JobSourceError):
    """Timeouts, connection errors or 5xx responses that persisted after a retry.

    Fatal: the API has just failed twice, so trying the next titles would spend
    two more calls each on an API that is down.
    """


class JobSourceMoved(JobSourceError):
    """The API answered with a redirect. It is not followed: the request carries the key."""


class LLMUnavailableError(ScoutError):
    """Every model in a role's chain failed with an API, network or quota error."""


class LLMQuotaError(LLMUnavailableError):
    """A provider said its rate limit or quota is reached. For reading postings the run stops
    here instead of crawling on the slow fallback (user decision, D69): resume later."""


class LLMOutputError(ScoutError):
    """Models answered, but never with output matching the schema, even after one repair round."""
