from __future__ import annotations

import io
import logging

from scout.log import RedactSecrets, configure_logging, redact, scrub

SECRET = "318a4d0-not-a-real-key"


def test_redact_replaces_every_occurrence():
    assert redact(f"url?app_key={SECRET}&x={SECRET}", [SECRET]) == "url?app_key=***&x=***"


def test_redact_ignores_trivially_short_values():
    assert redact("a b c", ["a"]) == "a b c"


def _logger_with_buffer() -> tuple[logging.Logger, io.StringIO]:
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.addFilter(RedactSecrets([SECRET]))
    logger = logging.getLogger("test.redaction")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger, buffer


def test_configure_logging_redacts_third_party_logs(capsys):
    configure_logging("INFO", [SECRET])
    logging.getLogger("urllib3").warning("GET /search?app_key=%s", SECRET)
    assert any(isinstance(f, RedactSecrets) for f in logging.getLogger().handlers[0].filters)
    err = capsys.readouterr().err
    assert SECRET not in err and "app_key=***" in err
    assert scrub(f"key={SECRET}") == "key=***"


def test_malformed_log_calls_do_not_raise():
    logger, buffer = _logger_with_buffer()
    logger.info("two placeholders %s %s", "only-one")  # a library bug must not crash our run
    assert "two placeholders" in buffer.getvalue()


def test_filter_redacts_messages_arguments_and_tracebacks():
    logger, buffer = _logger_with_buffer()
    logger.info("calling %s", f"https://api.example/search?app_key={SECRET}")
    try:
        raise RuntimeError(f"401 Client Error for url: ...app_key={SECRET}")
    except RuntimeError:
        logger.exception("request failed")
    output = buffer.getvalue()
    assert SECRET not in output
    assert "app_key=***" in output
