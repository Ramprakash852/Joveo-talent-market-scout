"""The live Adzuna API, behind the JobSource interface.

Contract (official OpenAPI spec, live terms and our own probe):
- GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}, keys as query parameters.
- Accept: application/json is required, or the API may answer in JSONP.
- At most 50 results per page; `count` is the total for the whole search.
- title_only = all words in the job title (any order); `what` = anywhere in the ad.
- 401/403/410 = bad key, 400/404 = bad parameters or country, 5xx = server, 429 undocumented.

Safety: the key is a query parameter, and `requests` puts it into URLs and error
messages (verified). No URL, request or raw exception text ever leaves this module;
errors are rebuilt from the status code and Adzuna's own error fields, with any key
value removed. Redirects are not followed: the request carries the key.

Quota: the test key allows 25 calls in total, so nothing is spent twice or unseen.
Every call is checked against a budget per run (kept on disk per thread, so a resume
does not reset it), throttled and counted on disk; the only retry is made here, where
it is counted too. Every response is recorded (scrubbed) for the offline source, and a
resumed run replays the pages it already paid for instead of paying again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import ConnectTimeoutError
from urllib3.util.retry import Retry

from scout.analysis.postings import clean_text, scrub_url
from scout.config import Settings
from scout.errors import (
    JobSourceAuthError,
    JobSourceBadRequest,
    JobSourceError,
    JobSourceMoved,
    JobSourceQuotaError,
    JobSourceUnavailable,
)
from scout.log import redact
from scout.models import Posting
from scout.sources.base import PAGE_SIZE, SearchPage, SourceQuery

log = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
TIMEOUT = (5, 20)  # seconds to connect, seconds to read
CITY_RADIUS_KM = 25  # Adzuna's documented default radius is ambiguous (5 or 10 km), so we always send it
# Quota wording seen from API gateways, in prose or as codes ("Rate limited", "rate-limit",
# "QUOTA_EXCEEDED"). Not the bare word "limit". It is only read from answers that cannot be
# echoing our query: a 400 or 404 may repeat a title such as "Sales Quota Analyst".
_LIMIT = re.compile(
    r"(?<![a-z])(usage|rate|request|call|api)s?[ _-]?limit(s|ed|ing)?(?![a-z])"
    r"|(?<![a-z])limits?[ _-](exceeded|reached)(?![a-z])"
    r"|(?<![a-z])quota(?![a-z])"
    r"|(?<![a-z])too[ _-]many[ _-]requests(?![a-z])",
    re.IGNORECASE,
)
_ECHOES_QUERY = (400, 404)


# --- Normalisation (pure) ------------------------------------------------------------------
def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: a JSON integer beyond float range
        return None
    return number if math.isfinite(number) and number > 0 else None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)  # a time without a zone is taken as UTC


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def normalize_adzuna(raw: Any, matched_query: str | None = None) -> Posting | None:
    """One Adzuna result -> our Posting, or None when it is unusable (not an object, no id, no title).

    Every field is read defensively: an odd value in one field empties that field, it never
    loses the whole result.
    """
    if not isinstance(raw, dict):
        return None
    raw_id, title = raw.get("id"), clean_text(_str(raw.get("title")))
    if isinstance(raw_id, bool) or not isinstance(raw_id, str | int) or not str(raw_id) or not title:
        return None
    location = _obj(raw.get("location"))
    area = location.get("area") if isinstance(location.get("area"), list) else []
    return Posting(
        id=str(raw_id),
        title=title,
        company=clean_text(_str(_obj(raw.get("company")).get("display_name"))) or None,
        location=clean_text(_str(location.get("display_name"))) or None,
        area=[name for name in (clean_text(_str(a)) for a in area) if name],
        created=_timestamp(raw.get("created")),
        description=clean_text(_str(raw.get("description"))),
        url=scrub_url(_str(raw.get("redirect_url")) or None),
        salary_min=_number(raw.get("salary_min")),
        salary_max=_number(raw.get("salary_max")),
        # Only an explicit 0 means the employer disclosed the salary (D12). The field arrives as
        # "0"/"1", 0/1 or a bool depending on the source; anything missing or unknown is treated
        # as Adzuna's own estimate, so it can never leak into the disclosed-salary band.
        salary_is_predicted=str(raw.get("salary_is_predicted")).strip().lower() not in {"0", "false"},
        contract_time=clean_text(_str(raw.get("contract_time"))) or None,
        contract_type=clean_text(_str(raw.get("contract_type"))) or None,
        category=clean_text(_str(_obj(raw.get("category")).get("label"))) or None,
        source="adzuna",
        matched_query=matched_query,
    )


def normalize_results(results: Any, matched_query: str | None = None) -> list[Posting]:
    """Every usable result of a page. An unusable one is skipped, never fatal: one odd ad must
    not lose a page that has already been paid for."""
    postings: list[Posting] = []
    skipped = 0
    for raw in results if isinstance(results, list) else []:
        try:
            posting = normalize_adzuna(raw, matched_query)
        except (ValueError, TypeError, AttributeError, ArithmeticError):  # ValidationError is a ValueError
            posting = None
        if posting is None:
            skipped += 1
        else:
            postings.append(posting)
    if skipped:
        log.info("skipped %d unusable job result(s)", skipped)
    return postings


def adzuna_params(query: SourceQuery) -> dict[str, Any]:
    """Search parameters (without keys). Never a sort direction: the two official specs disagree."""
    params: dict[str, Any] = {
        "results_per_page": PAGE_SIZE,
        "max_days_old": query.max_days_old,
        "sort_by": "date",
    }
    params["title_only" if query.match == "title" else "what"] = query.title
    if query.scope != "country":  # the endpoint is already per country
        params["where"] = query.where
    if query.scope == "city":
        params["distance"] = CITY_RADIUS_KM
    return params


def scrub_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """A response safe to store: no app id in links, no tracking token."""
    results = payload.get("results")
    clean_results = []
    for result in results if isinstance(results, list) else []:
        if isinstance(result, dict):
            clean = {k: v for k, v in result.items() if k != "adref"}
            clean["redirect_url"] = scrub_url(_str(result.get("redirect_url")) or None)
            clean_results.append(clean)
    return {**payload, "results": clean_results}


def page_count(payload: dict[str, Any]) -> int:
    total = _number(payload.get("count"))
    return int(total) if total else 0


# --- Call accounting -----------------------------------------------------------------------
class CallCounter:
    """Live calls made from this machine, on disk: Adzuna does not report remaining quota.

    Counted in total, per day (shown by `scout doctor`) and per run (so a run's budget
    survives `scout resume`, which starts a new process). Written atomically, so a crash
    never leaves a half-written file; a file that is damaged anyway is kept aside, not
    silently overwritten. (Two scout processes at the same moment could still lose a count:
    accepted, it is a single-user CLI.)
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _load(self) -> dict[str, Any] | None:
        """The file's content; {} when there is no file; None when it is damaged."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def read(self) -> dict[str, Any]:
        data = self._load() or {}

        def counts(key: str) -> dict[str, int]:
            value = data.get(key)
            if not isinstance(value, dict):
                return {}
            return {str(k): v for k, v in value.items() if isinstance(v, int) and not isinstance(v, bool)}

        total = data.get("total")
        return {
            "total": total if isinstance(total, int) and not isinstance(total, bool) else 0,
            "by_day": counts("by_day"),
            "by_run": counts("by_run"),
        }

    def spent_by(self, run_id: str) -> int:
        return self.read()["by_run"].get(run_id, 0)

    def add(self, run_id: str | None, calls: int = 1, *, day: str | None = None) -> None:
        """Add (or, with calls=-1, take back) calls. `day` lets an undo hit the same day."""
        if self._load() is None and self.path.exists():
            aside = self.path.with_name(f"{self.path.stem}.damaged.json")
            os.replace(self.path, aside)
            log.warning(
                "the Adzuna call counter was unreadable; kept as %s, counting again from 0", aside.name
            )
        data = self.read()
        day = day or today()
        data["total"] = max(0, data["total"] + calls)
        data["by_day"][day] = max(0, data["by_day"].get(day, 0) + calls)
        if run_id:
            data["by_run"][run_id] = max(0, data["by_run"].get(run_id, 0) + calls)
        write_atomically(self.path, json.dumps(data, indent=1))


def today() -> str:
    return datetime.now(UTC).date().isoformat()


def write_atomically(path: Path, text: str) -> None:
    """Write through a temporary file and os.replace: never a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"Accept": "application/json", "User-Agent": "talent-market-scout/0.1"})
    # urllib3 may only retry a failed connection: that request never reached Adzuna. Every
    # status answer (429 and 503 with Retry-After included) must reach _payload_or_raise, and
    # the one retry that can cost a call is made by AdzunaSource._get, where it is counted.
    retry = Retry(
        total=1,
        connect=1,
        read=0,
        status=0,
        other=0,
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=False,
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class _NotSent(JobSourceUnavailable):
    """No connection could be made, so no request reached Adzuna (and no call was spent)."""


def _never_sent(exc: requests.RequestException) -> bool:
    """True when the request never left this machine. Decided by urllib3's reason, not the
    exception class: with read=0 a read timeout also arrives as requests.ConnectionError."""
    if isinstance(exc, requests.ConnectTimeout):
        return True
    reason = getattr(exc.args[0], "reason", None) if exc.args else None
    return isinstance(reason, ConnectTimeoutError)  # NewConnectionError (refused, DNS) is a subclass


# --- The live source -----------------------------------------------------------------------
class AdzunaSource:
    """Live Adzuna search with a per-run call budget, throttling, counting, recording and replay."""

    name = "Adzuna API (live)"

    def __init__(self, settings: Settings, *, session: Any = None) -> None:
        settings.require("adzuna_app_id", "adzuna_app_key")
        self._app_id, self._app_key = settings.adzuna_app_id, settings.adzuna_app_key  # SecretStr until used
        self._session = session or _session()
        self._budget = settings.adzuna_max_calls_per_run
        self._min_interval = settings.adzuna_min_interval_s
        self._recordings = settings.offline_dir
        self.counter = CallCounter(settings.cache_dir / "adzuna_calls.json")
        self.calls_this_run = 0  # calls made by this process (the budget itself is kept per run, on disk)
        self._last_call = 0.0

    def __repr__(self) -> str:  # tracing and logs may print objects: never show more than the name
        return f"<{self.name}>"

    def search(self, query: SourceQuery) -> SearchPage:
        target = self._recording_path(query)
        payload = self._replay(target, query.run_id)
        if payload is None:
            payload = self._get(query)
            self._record(target, query, payload)
        return SearchPage(
            total_matches=page_count(payload), postings=normalize_results(payload.get("results"), query.title)
        )

    # --- calls ---
    def _spent(self, run_id: str | None) -> int:
        return self.counter.spent_by(run_id) if run_id else self.calls_this_run

    def _get(self, query: SourceQuery) -> dict[str, Any]:
        """One call, retried once on a server error or timeout if the run's budget allows."""
        url = BASE_URL.format(country=query.country, page=query.page)
        params = adzuna_params(query)
        try:
            return self._call(url, params, query.run_id)
        except _NotSent:
            raise  # urllib3 already retried the connection once
        except JobSourceUnavailable:
            if self._spent(query.run_id) >= self._budget:
                raise
            log.info("Adzuna did not answer properly; retrying once")
            return self._call(url, params, query.run_id)  # the throttle spaces the retry out

    def _call(self, url: str, params: dict[str, Any], run_id: str | None) -> dict[str, Any]:
        if self._spent(run_id) >= self._budget:
            raise JobSourceQuotaError(f"the per-run budget of {self._budget} Adzuna calls is used up")
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        day = today()
        self.calls_this_run += 1
        self.counter.add(run_id, day=day)  # before sending: a call that times out may still have cost one
        self._last_call = time.monotonic()
        try:
            auth = {"app_id": self._app_id.get_secret_value(), "app_key": self._app_key.get_secret_value()}
            response = self._session.get(
                url, params={**auth, **params}, timeout=TIMEOUT, allow_redirects=False
            )
        except requests.RequestException as exc:
            failure, never_sent = type(exc).__name__, _never_sent(exc)
        else:
            return _payload_or_raise(response, self._secrets())
        # Out of the except block on purpose: the requests exception's message holds the URL, and
        # so the key. Nothing raised from here can carry it along as its __context__.
        if never_sent:
            self.calls_this_run -= 1
            self.counter.add(run_id, -1, day=day)
            raise _NotSent(f"could not connect to Adzuna ({failure})")
        raise JobSourceUnavailable(f"Adzuna did not answer ({failure})")

    def _secrets(self) -> tuple[str, str]:
        return self._app_id.get_secret_value(), self._app_key.get_secret_value()

    # --- recordings ---
    def _recording_path(self, query: SourceQuery) -> Path:
        """One file per page and run: another run fetching the same page later must not
        overwrite (and so take away) this run's copy. Without a run, one shared file."""
        key = hashlib.sha1(
            json.dumps([query.country, query.page, adzuna_params(query)], sort_keys=True).encode()
        ).hexdigest()[:16]
        if query.run_id:
            key += "-" + hashlib.sha1(query.run_id.encode()).hexdigest()[:8]
        return self._recordings / query.country / f"{key}.json"

    @staticmethod
    def _replay(path: Path, run_id: str | None) -> dict[str, Any] | None:
        """This run's own recording of this exact page, if it has one: a resumed run (after a
        crash or Ctrl+C in the middle of a search) does not pay for the same page twice."""
        if not run_id:
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        meta = record.get("meta") if isinstance(record, dict) else None
        payload = record.get("payload") if isinstance(record, dict) else None
        if not isinstance(meta, dict) or meta.get("run_id") != run_id or not isinstance(payload, dict):
            return None
        log.info("reusing a page this run already fetched (no API call)")
        return payload

    def _record(self, path: Path, query: SourceQuery, payload: dict[str, Any]) -> None:
        """Save the scrubbed response so the offline source can replay it. Never fatal: the
        call is already paid for, and its postings must still reach the run."""
        try:
            record = {
                "meta": {
                    "source": "adzuna",
                    "country": query.country,
                    "page": query.page,
                    "params": adzuna_params(query),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "run_id": query.run_id,
                },
                "payload": scrub_payload(payload),
            }
            # ASCII escapes: a lone surrogate (an emoji cut in half) cannot fail the write.
            write_atomically(path, json.dumps(record, ensure_ascii=True))
        except (OSError, ValueError, TypeError) as exc:
            log.warning("could not record an Adzuna response: %s", type(exc).__name__)


def _error_detail(response: Any, secrets: Iterable[str]) -> tuple[str, str]:
    """(Adzuna's exception code, a short readable detail) from an error answer, keys removed.
    Redacted before anything is cut, so no part of a key can survive at a cut."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        code = redact(str(body.get("exception") or ""), secrets)
        detail = redact(str(body.get("display") or ""), secrets) or code
    else:  # gateways often answer in plain text, e.g. "Usage limit exceeded"
        code, detail = "", redact(str(getattr(response, "text", "") or ""), secrets)
    return code[:100], clean_text(detail[:5000])[:200]


def _payload_or_raise(response: Any, secrets: Iterable[str] = ()) -> dict[str, Any]:
    """Map Adzuna's answer to data or to one of our errors. Messages never contain the URL.

    Only a 400 (this query's parameters) is not fatal: anything else would repeat for every
    query of the run, so it stops the search (see JobSourceError.fatal).
    """
    status = response.status_code
    if status == 200:
        try:
            payload = response.json()
        except ValueError:
            raise JobSourceUnavailable("Adzuna sent a response that is not JSON") from None
        if not isinstance(payload, dict):
            raise JobSourceUnavailable("Adzuna sent an unexpected response")
        return payload
    if 300 <= status < 400:
        raise JobSourceMoved(
            f"Adzuna redirected the search (HTTP {status}); not followed, as it carries the key"
        )
    code, detail = _error_detail(response, secrets)
    said = f": {detail}" if detail else ""
    quota_words = status not in _ECHOES_QUERY and _LIMIT.search(f"{code} {detail}")
    if status == 429 or quota_words:  # before auth: a 403 can mean "usage limit exceeded"
        raise JobSourceQuotaError(f"Adzuna's rate limit or call quota is reached (HTTP {status}){said}")
    if status in (401, 403, 410) or code == "AUTH_FAIL":
        raise JobSourceAuthError(f"Adzuna rejected the API key (HTTP {status})")
    if status == 400:
        raise JobSourceBadRequest(f"Adzuna rejected the search (HTTP {status}){said}")
    if status == 404:
        raise JobSourceError(f"Adzuna does not know this search: wrong country or address (HTTP 404){said}")
    if status == 408 or status >= 500:
        raise JobSourceUnavailable(f"Adzuna had a server error (HTTP {status})")
    raise JobSourceError(f"Adzuna answered HTTP {status}{said}")
