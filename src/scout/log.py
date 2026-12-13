"""Logging with secret redaction.

`requests` puts query parameters, including the Adzuna key, into URLs and
HTTPError messages (verified). So every log record passes through a filter
that replaces configured secret values with ***, and the CLI runs the error
text it prints itself through `scrub()`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from rich.console import Console
from rich.logging import RichHandler

_known_secrets: list[str] = []  # filled by configure_logging(); read by scrub() and the filter


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace every secret value in `text` with ***."""
    for secret in secrets:
        if secret and len(secret) >= 4:  # never "redact" trivial strings
            text = text.replace(secret, "***")
    return text


def scrub(text: str) -> str:
    """Redact every secret registered by configure_logging()."""
    return redact(text, _known_secrets)


class RedactSecrets(logging.Filter):
    """Logging filter that removes secrets from messages, arguments and tracebacks."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = secrets  # shared list, so later configure_logging() calls apply too

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a library's malformed log call: keep the text, never raise into the caller
            message = f"{record.msg} {record.args!r}"
        record.msg, record.args = redact(message, self._secrets), None
        if record.exc_info:
            text = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact(text, self._secrets)
        return True  # never drop a record, only clean it


def configure_logging(level: str, secrets: Iterable[str]) -> None:
    """Logs go to stderr, so they never mix with the CLI's own output; secrets are redacted."""
    _known_secrets[:] = [s for s in secrets if s]
    handler = RichHandler(
        console=Console(stderr=True), show_time=False, show_path=False, markup=False, rich_tracebacks=False
    )
    handler.addFilter(RedactSecrets(_known_secrets))
    root = logging.getLogger()
    root.handlers = [handler]  # one handler for everything, including third-party libraries
    root.setLevel(logging.WARNING)  # libraries: warnings and errors only
    logging.getLogger("scout").setLevel(level)  # our own code: LOG_LEVEL from .env
    logging.captureWarnings(True)  # Python warnings also go through the redacting handler
