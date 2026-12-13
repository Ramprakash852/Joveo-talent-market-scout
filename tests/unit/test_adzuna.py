"""The Adzuna source, offline: normalisation, request parameters, errors, budget, recording, replay."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta

import pytest
import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError, ReadTimeoutError

from scout.analysis.postings import clean_text, scrub_url, title_matches
from scout.config import Settings
from scout.errors import (
    ConfigError,
    JobSourceAuthError,
    JobSourceBadRequest,
    JobSourceError,
    JobSourceMoved,
    JobSourceQuotaError,
    JobSourceUnavailable,
)
from scout.models import Posting
from scout.sources.adzuna import (
    AdzunaSource,
    _session,
    adzuna_params,
    normalize_adzuna,
    normalize_results,
    scrub_payload,
)
from scout.sources.base import SourceQuery
from scout.sources.offline import OfflineSource
from scout.tools import pages_to_fetch
from tests.fakes import FakeResponse, FakeSession, adzuna_result

KEY = "test-key-0123456789abcdef"
QUERY = SourceQuery(
    country="in", title="Data Analyst", match="title", where="Bangalore", scope="city", max_days_old=30
)
EMPTY = FakeResponse(200, {"count": 0, "results": []})


def page(*results, count=None):
    return FakeResponse(200, {"count": len(results) if count is None else count, "results": list(results)})


# --- Text helpers ------------------------------------------------------------------------------
def test_clean_text_handles_adzuna_artifacts():
    assert clean_text("A&xa;&xa;B \\n C <strong>D</strong> &amp; E\xa0F") == "A B C D & E F"
    assert clean_text(None) == ""


def test_clean_text_keeps_angle_brackets_that_are_text():
    assert (
        clean_text("Experience: &lt;5 years in SQL; salary &gt; 10 LPA. Python")
        == "Experience: <5 years in SQL; salary > 10 LPA. Python"
    )
    assert clean_text("Pay: <£30k & bonus > target") == "Pay: <£30k & bonus > target"
    assert clean_text("<p>SQL</p><br/>Python") == "SQL Python"
    # Real tags are removed before entities are decoded, so text written with entities survives.
    assert clean_text("Salary &lt;negotiable&gt; SQL") == "Salary <negotiable> SQL"


def test_clean_text_replaces_a_lone_surrogate():
    assert clean_text("Great team \ud83d") == "Great team \ufffd"


def test_scrub_url_removes_the_app_id_and_tracking():
    url = "https://www.adzuna.in/details/1?utm_medium=api&utm_source=APPID123&keep=1"
    assert scrub_url(url) == "https://www.adzuna.in/details/1?keep=1"


@pytest.mark.parametrize(
    ("query", "title", "match"),
    [
        ("Data Analyst", "Senior Analyst, Data Automation", True),  # any order, extra words
        ("Data Analyst", "Data Entry Operator", False),
        ("C++ Developer", "Senior C++ Developer", True),
        ("C++ Developer", "C Developer", False),
        ("Analista de Dados", "ANALISTA DE DADOS SÊNIOR", True),
    ],
)
def test_title_matches_like_adzuna_title_only(query, title, match):
    assert title_matches(query, title) is match


# --- Normalisation -------------------------------------------------------------------------------
def test_normalize_maps_cleans_and_scrubs():
    posting = normalize_adzuna(adzuna_result(1, salary_min="1100000", salary_max=1800000), "Data Analyst")
    assert posting.id == "1001" and posting.company == "Company 1"
    assert posting.description.endswith("Python required Apply now")
    assert posting.url == "https://www.adzuna.in/details/1001"  # no app id
    assert (posting.salary_min, posting.salary_max, posting.salary_is_predicted) == (
        1100000.0,
        1800000.0,
        False,
    )
    assert posting.area == ["India", "Karnataka", "Bangalore"] and posting.matched_query == "Data Analyst"
    assert posting.created == datetime(2026, 12, 9, 9, tzinfo=UTC)


@pytest.mark.parametrize(
    ("raw", "predicted"),
    [
        ("1", True),
        (1, True),
        (True, True),
        ("0", False),
        (0, False),
        (False, False),
        (None, True),  # unknown is never "disclosed by the employer" (D12)
        ("", True),
        ("unknown", True),
    ],
)
def test_predicted_salary_flag_in_every_shape(raw, predicted):
    assert normalize_adzuna(adzuna_result(1, salary_is_predicted=raw)).salary_is_predicted is predicted


def test_a_posting_salary_is_an_estimate_unless_a_source_says_otherwise():
    assert Posting(id="x", title="Data Analyst").salary_is_predicted is True


def test_a_missing_predicted_flag_counts_as_an_estimate():
    raw = adzuna_result(1, salary_min=900000)
    del raw["salary_is_predicted"]
    assert normalize_adzuna(raw).salary_is_predicted is True


def test_unusable_results_give_none():
    assert normalize_adzuna(adzuna_result(1, title=None)) is None
    assert normalize_adzuna({**adzuna_result(1), "id": None}) is None
    assert normalize_adzuna({**adzuna_result(1), "id": {"x": 1}}) is None
    assert normalize_adzuna("not a result") is None


def test_an_odd_field_empties_only_that_field():
    posting = normalize_adzuna(
        adzuna_result(
            1,
            salary_min="n/a",
            salary_max=-5,
            created="garbage",
            company="Acme",  # a string, not an object
            location="Bangalore",
            category="IT Jobs",
            contract_time=1,
        )
    )
    assert posting.id == "1001" and posting.title == "Data Analyst"
    assert (posting.salary_min, posting.salary_max, posting.created) == (None, None, None)
    assert (posting.company, posting.location, posting.area, posting.category, posting.contract_time) == (
        None,
        None,
        [],
        None,
        None,
    )


def test_a_time_without_a_zone_is_taken_as_utc():
    posting = normalize_adzuna(adzuna_result(1, created="2026-12-11T09:00:00"))
    assert posting.created == datetime(2026, 12, 11, 9, tzinfo=UTC)


def test_normalize_results_skips_what_it_cannot_use():
    results = [adzuna_result(1), "junk", {"id": "x"}, None, adzuna_result(2)]
    assert [p.id for p in normalize_results(results, "Data Analyst")] == ["1001", "1002"]
    assert normalize_results({"not": "a list"}) == []


def test_scrub_payload_removes_tracking_from_stored_responses():
    clean = scrub_payload({"count": 1, "results": [adzuna_result(1), "junk"]})
    assert len(clean["results"]) == 1 and "adref" not in clean["results"][0]
    assert "APPID123" not in json.dumps(clean)
    assert scrub_payload({"count": 0, "results": "?"})["results"] == []


# --- Request parameters and the HTTP session --------------------------------------------------------
def test_params_follow_the_contract():
    city = adzuna_params(QUERY)
    assert city == {
        "results_per_page": 50,
        "max_days_old": 30,
        "sort_by": "date",
        "title_only": "Data Analyst",
        "where": "Bangalore",
        "distance": 25,
    }
    keywords = adzuna_params(SourceQuery("us", "Data Analyst", "keywords", "Texas", "region", 60))
    assert keywords["what"] == "Data Analyst" and "title_only" not in keywords and "distance" not in keywords
    country = adzuna_params(SourceQuery("in", "Data Engineer", "title", "India", "country", 30))
    assert "where" not in country  # the endpoint is already per country
    assert not any("sort_dir" in k for k in (*city, *keywords, *country))
    assert adzuna_params(dataclasses.replace(QUERY, run_id="t1")) == city  # the run is not a parameter


def test_session_asks_for_json():
    assert _session().headers["Accept"] == "application/json"


def test_the_http_layer_never_retries_an_answer_on_its_own():
    """Only failed connections are retried by urllib3; every status answer reaches our code,
    including a 429 or 503 with Retry-After (which urllib3 would otherwise retry, unseen)."""
    retry = _session().get_adapter("https://api.adzuna.com").max_retries
    assert (retry.connect, retry.read, retry.status) == (1, 0, 0)
    for status in (429, 500, 503):
        assert not retry.is_retry("GET", status, has_retry_after=True)


# --- The live source with a fake HTTP session ----------------------------------------------------------
def source(tmp_path, *responses, budget=3) -> tuple[AdzunaSource, FakeSession]:
    settings = Settings(
        _env_file=None,
        adzuna_app_id="test-id-1234",
        adzuna_app_key=KEY,
        cache_dir=tmp_path / "cache",
        offline_dir=tmp_path / "recordings",
        adzuna_min_interval_s=0,
        adzuna_max_calls_per_run=budget,
    )
    session = FakeSession(*responses)
    return AdzunaSource(settings, session=session), session


def test_a_page_is_fetched_parsed_counted_and_recorded(tmp_path):
    adzuna, session = source(tmp_path, page(adzuna_result(1), adzuna_result(2), count=65))
    result = adzuna.search(QUERY)
    assert result.total_matches == 65 and [p.id for p in result.postings] == ["1001", "1002"]
    [call] = session.calls
    assert call["url"].endswith("/jobs/in/search/1") and call["params"]["app_key"] == KEY
    assert call["timeout"] == (5, 20) and call["redirects"] is False  # the request carries the key
    assert adzuna.counter.read()["total"] == 1
    [recording] = list((tmp_path / "recordings" / "in").glob("*.json"))
    text = recording.read_text(encoding="utf-8")
    assert KEY not in text and "test-id-1234" not in text and "APPID123" not in text  # nothing secret stored


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            FakeResponse(401, {"exception": "AUTH_FAIL", "display": "Authorisation failed"}),
            JobSourceAuthError,
        ),
        (FakeResponse(410, {}), JobSourceAuthError),
        (FakeResponse(429, ValueError("not json")), JobSourceQuotaError),
        (FakeResponse(403, {"display": "Usage limit exceeded"}), JobSourceQuotaError),
        (FakeResponse(403, ValueError("text"), text="Usage limit exceeded"), JobSourceQuotaError),
        (FakeResponse(400, {"display": "Unknown parameter"}), JobSourceBadRequest),
        (FakeResponse(400, {"display": "No results for Credit Limit Analyst"}), JobSourceBadRequest),
        (FakeResponse(404, {}), JobSourceError),
        (FakeResponse(503, {}), JobSourceUnavailable),
        (FakeResponse(200, ValueError("jsonp")), JobSourceUnavailable),
        (FakeResponse(302, {}), JobSourceMoved),
        (FakeResponse(418, {}), JobSourceError),
        (requests.Timeout(f"read timed out for url ...app_key={KEY}"), JobSourceUnavailable),
    ],
)
def test_errors_are_mapped_and_never_contain_the_key(tmp_path, response, error):
    adzuna, _ = source(tmp_path, response)
    with pytest.raises(error) as raised:
        adzuna.search(QUERY)
    assert KEY not in str(raised.value) and "app_key" not in str(raised.value)


def test_an_error_message_that_echoes_the_key_is_redacted(tmp_path):
    adzuna, _ = source(tmp_path, FakeResponse(400, {"display": f"Bad request {KEY}"}))
    with pytest.raises(JobSourceBadRequest) as raised:
        adzuna.search(QUERY)
    assert KEY not in str(raised.value) and "***" in str(raised.value)


def test_fatal_means_stop_searching_in_this_run():
    for error in (
        JobSourceError,
        JobSourceAuthError,
        JobSourceQuotaError,
        JobSourceUnavailable,
        JobSourceMoved,
    ):
        assert error("x").fatal
    assert not JobSourceBadRequest("x").fatal  # a problem with one query only


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (FakeResponse(403, {"exception": "QUOTA_EXCEEDED"}), JobSourceQuotaError),
        (FakeResponse(402, ValueError("text"), text="Rate limited"), JobSourceQuotaError),
        (FakeResponse(503, {"display": "rate-limit exceeded"}), JobSourceQuotaError),  # not retried
        (FakeResponse(400, {"display": "Invalid title_only: Sales Quota Analyst"}), JobSourceBadRequest),
        (FakeResponse(404, {"display": "No search for Rate Limit Engineer"}), JobSourceError),
    ],
)
def test_quota_wording_is_read_only_where_it_cannot_be_our_query(tmp_path, response, error):
    adzuna, session = source(tmp_path, response, EMPTY)
    with pytest.raises(JobSourceError) as raised:
        adzuna.search(QUERY)
    assert type(raised.value) is error and len(session.calls) == 1


@pytest.mark.parametrize("status", [404, 402, 405, 409, 422, 451, 204])
def test_answers_that_would_repeat_for_every_query_are_fatal(tmp_path, status):
    adzuna, _ = source(tmp_path, FakeResponse(status, {}))
    with pytest.raises(JobSourceError) as raised:
        adzuna.search(QUERY)
    assert raised.value.fatal


def test_no_part_of_a_key_survives_a_cut(tmp_path):
    echo = "<div>" * 393 + f"GET /search/1?app_key={KEY}" + "</div>" * 300  # key starts at 1987
    adzuna, _ = source(tmp_path, FakeResponse(404, ValueError("html"), text=echo))
    with pytest.raises(JobSourceError) as raised:
        adzuna.search(QUERY)
    assert KEY[:6] not in str(raised.value)


def test_a_failure_never_carries_the_request_url_along(tmp_path, monkeypatch):
    """Even if undoing the count fails, the requests exception (its message holds the URL and
    the key) must not be attached as the new error's context: tracers print the whole chain."""
    failure = requests.ConnectionError(
        MaxRetryError(None, f"/x?app_key={KEY}", NewConnectionError(None, "no"))
    )
    adzuna, _ = source(tmp_path, failure)
    real_add = adzuna.counter.add

    def add(run_id, calls=1, **kwargs):
        if calls < 0:
            raise PermissionError("counter file locked")
        real_add(run_id, calls, **kwargs)

    monkeypatch.setattr(adzuna.counter, "add", add)
    with pytest.raises(PermissionError) as raised:
        adzuna.search(QUERY)
    chain, error = [], raised.value
    while error is not None:
        chain.append(repr(error))
        error = error.__cause__ or error.__context__
    assert not any(KEY in text for text in chain)


# --- Retries: each attempt that may cost a call is counted -----------------------------------------
def test_a_server_error_is_retried_once_and_both_calls_are_counted(tmp_path):
    adzuna, session = source(tmp_path, FakeResponse(503, {}), page(adzuna_result(1)))
    assert adzuna.search(QUERY).total_matches == 1
    assert len(session.calls) == 2 and adzuna.calls_this_run == 2 and adzuna.counter.read()["total"] == 2


@pytest.mark.parametrize(
    "timeout",
    [
        requests.ReadTimeout("slow"),
        # The shape a real read timeout takes with this Retry config (verified on a loopback server):
        requests.ConnectionError(MaxRetryError(None, "/x", ReadTimeoutError(None, "/x", "read timed out"))),
    ],
)
def test_a_read_timeout_reached_adzuna_so_it_is_counted_and_retried_once(tmp_path, timeout):
    adzuna, session = source(tmp_path, timeout, page(adzuna_result(1)))
    assert adzuna.search(QUERY).total_matches == 1
    assert len(session.calls) == 2 and adzuna.counter.read()["total"] == 2


@pytest.mark.parametrize(
    "failure",
    [
        requests.ConnectionError(MaxRetryError(None, "/x", NewConnectionError(None, "refused"))),
        requests.ConnectTimeout("connect timed out"),
    ],
)
def test_a_connection_that_never_opened_costs_nothing_and_is_not_retried_again(tmp_path, failure):
    adzuna, session = source(tmp_path, failure)
    with pytest.raises(JobSourceUnavailable, match="could not connect"):
        adzuna.search(dataclasses.replace(QUERY, run_id="thread-1"))
    assert len(session.calls) == 1  # urllib3 already retried the connection
    counts = adzuna.counter.read()
    assert adzuna.calls_this_run == 0 and counts["total"] == 0 and counts["by_run"] == {"thread-1": 0}
    assert sum(counts["by_day"].values()) == 0


@pytest.mark.parametrize(
    "response", [FakeResponse(400, {}), FakeResponse(429, {}), FakeResponse(401, {}), FakeResponse(302, {})]
)
def test_answers_that_will_not_change_are_not_retried(tmp_path, response):
    adzuna, session = source(tmp_path, response, EMPTY)
    with pytest.raises(JobSourceError):
        adzuna.search(QUERY)
    assert len(session.calls) == 1


def test_no_retry_past_the_budget(tmp_path):
    adzuna, session = source(tmp_path, FakeResponse(503, {}), budget=1)
    with pytest.raises(JobSourceUnavailable):  # the real error, not "budget used up"
        adzuna.search(QUERY)
    assert len(session.calls) == 1


# --- The budget belongs to the run, and a run never pays twice for a page ------------------------
def test_the_per_run_budget_stops_before_calling(tmp_path):
    adzuna, session = source(tmp_path, EMPTY, budget=2)
    adzuna.search(QUERY)
    adzuna.search(dataclasses.replace(QUERY, page=2))
    with pytest.raises(JobSourceQuotaError, match="per-run budget of 2"):
        adzuna.search(dataclasses.replace(QUERY, page=3))
    assert len(session.calls) == 2  # the third call never reached Adzuna


def test_the_budget_survives_a_new_process(tmp_path):
    """`scout resume` builds a new source: the run's spending is read back from disk."""
    run = dataclasses.replace(QUERY, run_id="thread-1")
    first, _ = source(tmp_path, EMPTY, budget=2)
    first.search(run)
    first.search(dataclasses.replace(run, page=2))
    second, session = source(tmp_path, EMPTY, budget=2)
    with pytest.raises(JobSourceQuotaError):
        second.search(dataclasses.replace(run, page=3))
    assert session.calls == []
    second.search(dataclasses.replace(run, run_id="thread-2", page=3))  # another run has its own budget
    assert len(session.calls) == 1


def test_a_run_replays_pages_it_already_paid_for(tmp_path):
    run = dataclasses.replace(QUERY, run_id="thread-1")
    first, session = source(tmp_path, page(adzuna_result(1), adzuna_result(2)))
    first.search(run)
    resumed, resumed_session = source(tmp_path, page(adzuna_result(3)))  # a new process
    replayed = resumed.search(run)
    assert [p.id for p in replayed.postings] == ["1001", "1002"] and resumed_session.calls == []
    assert replayed.postings[0].url == "https://www.adzuna.in/details/1001"  # the scrubbed copy
    fresh = resumed.search(dataclasses.replace(run, run_id="thread-2"))  # a new run gets fresh data
    assert [p.id for p in fresh.postings] == ["1003"] and len(resumed_session.calls) == 1
    assert first.counter.read()["by_run"] == {"thread-1": 1, "thread-2": 1}


def test_another_run_fetching_the_same_page_does_not_take_away_this_runs_copy(tmp_path):
    run_a = dataclasses.replace(QUERY, run_id="run-a")
    first, _ = source(tmp_path, page(adzuna_result(1)))
    first.search(run_a)
    first.search(dataclasses.replace(run_a, run_id="run-b"))  # same page, another run, later
    resumed, session = source(tmp_path, page(adzuna_result(2)))
    assert [p.id for p in resumed.search(run_a).postings] == ["1001"] and session.calls == []


def test_a_page_without_a_run_is_never_replayed(tmp_path):
    adzuna, session = source(tmp_path, EMPTY)
    adzuna.search(QUERY)
    adzuna.search(QUERY)
    assert len(session.calls) == 2


# --- The counter file --------------------------------------------------------------------------------------
@pytest.mark.parametrize(("content", "total"), [("[1, 2]", 1), ('{"total": 11}', 12), ("not json", 1)])
def test_a_damaged_or_partial_counter_file_keeps_working(tmp_path, content, total):
    adzuna, _ = source(tmp_path)
    adzuna.counter.path.parent.mkdir(parents=True, exist_ok=True)
    adzuna.counter.path.write_text(content, encoding="utf-8")
    adzuna.counter.add("thread-1")
    data = adzuna.counter.read()
    assert data["total"] == total and sum(data["by_day"].values()) == 1 and data["by_run"] == {"thread-1": 1}
    damaged = adzuna.counter.path.with_name("adzuna_calls.damaged.json")
    assert damaged.exists() == (total == 1)  # an unreadable file is kept aside, never silently lost


def test_an_undo_never_takes_a_count_below_zero(tmp_path):
    adzuna, _ = source(tmp_path)
    adzuna.counter.add("thread-1", -1, day="2026-12-14")
    assert adzuna.counter.read() == {"total": 0, "by_day": {"2026-12-14": 0}, "by_run": {"thread-1": 0}}


# --- Recording is never fatal ------------------------------------------------------------------------------
def test_odd_text_never_loses_a_paid_page(tmp_path):
    broken = [
        adzuna_result(1, description="Great team \ud83d"),  # an emoji cut in half
        adzuna_result(2, redirect_url="https://[www.adzuna.in/details/2"),  # a malformed link
        adzuna_result(3, salary_min=10**400),  # a number beyond float range
    ]
    run = dataclasses.replace(QUERY, run_id="thread-1")
    adzuna, _ = source(tmp_path, page(*broken, count=10**400))
    result = adzuna.search(run)
    assert [p.id for p in result.postings] == ["1001", "1002", "1003"]
    assert result.postings[0].description == "Great team \ufffd" and result.postings[1].url is None
    assert result.postings[2].salary_min is None and result.total_matches == 0
    json.dumps([p.model_dump(mode="json") for p in result.postings])  # safe to checkpoint
    resumed, session = source(tmp_path, EMPTY)  # the recording was written, so a resume replays it
    assert len(resumed.search(run).postings) == 3 and session.calls == []


# --- Recording and replay offline ------------------------------------------------------------------------
def test_a_live_recording_replays_offline(tmp_path):
    recent = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    results = [adzuna_result(i, created=recent) for i in (1, 2)]
    adzuna, _ = source(tmp_path, page(*results))
    live = adzuna.search(QUERY)
    offline = OfflineSource(tmp_path / "recordings").search(QUERY)

    def by_id(page):
        return sorted((p.model_dump() for p in page.postings), key=lambda p: p["id"])

    assert len(live.postings) == 2 and by_id(offline) == by_id(live)


def test_live_source_needs_keys(tmp_path):
    with pytest.raises(ConfigError, match="ADZUNA_APP_ID"):
        AdzunaSource(Settings(_env_file=None, cache_dir=tmp_path))


def test_the_source_never_shows_its_keys(tmp_path):
    adzuna, _ = source(tmp_path)
    assert KEY not in repr(adzuna) and KEY not in str(vars(adzuna))


# --- Which pages to fetch ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("total", "wanted", "pages"),
    [
        (0, 150, []),
        (40, 150, []),  # one page holds everything
        (65, 150, [2]),
        (150, 150, [2, 3]),
        (160, 150, [2, 3]),  # the partial last page (4) would buy 10 postings for a full call
        (101, 100, [2]),
        (230, 200, [2, 3, 4]),
        (500, 150, [6, 10]),  # 3 of 10 full pages, spread across the newest-first list
        (510, 150, [6, 10]),
        (27321, 150, [11, 20]),  # never deeper than MAX_PAGE
        (27321, 1000, list(range(2, 21))),
        (500, 50, []),  # one page reaches the target
        (500, 0, []),
    ],
)
def test_pages_to_fetch(total, wanted, pages):
    assert pages_to_fetch(total, wanted) == pages


@pytest.mark.parametrize(
    ("start", "total", "wanted", "pages"),
    [
        (2, 120, 150, [3]),  # 30 days had 63: start at page 2, continue in order
        (2, 88, 150, []),  # 88 results: page 2 is the last
        (3, 500, 50, [4]),  # 50 more wanted: one more page
        (3, 500, 60, [4, 5]),
        (2, 5000, 1000, list(range(3, 21))),  # never past MAX_PAGE
    ],
)
def test_pages_after_a_later_start(start, total, wanted, pages):
    from scout.tools import pages_after

    assert pages_after(start, total, wanted) == pages
