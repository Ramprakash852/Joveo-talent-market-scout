"""Broadening through the real graph: reposts, the "enough postings?" count and the ladder."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr

from scout.analysis.postings import title_matches
from scout.errors import JobSourceAuthError
from scout.graph import build_graph, open_checkpointer
from scout.models import JobQuery, Posting, SearchPlan
from scout.sources.adzuna import AdzunaSource, CallCounter
from scout.sources.base import PAGE_SIZE, SearchPage
from scout.sources.offline import OfflineSource
from scout.state import ScoutContext, initial_state
from scout.tools import run_search
from tests.fakes import (
    FakeSource,
    PagedSession,
    adzuna_result,
    assessment,
    fake_bundle,
    fake_model,
    plan_reply,
)

AUSTIN = {"display_name": "Austin, Travis County", "area": ["US", "Texas", "Travis County", "Austin"]}
HOUSTON = {"display_name": "Houston, Harris County", "area": ["US", "Texas", "Harris County", "Houston"]}


def record(directory, results, name="r1"):
    path = directory / "us" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": "adzuna",
        "country": "us",
        "page": 1,
        "params": {},
        "fetched_at": "2026-12-12T00:00:00+00:00",
    }
    path.write_text(
        json.dumps({"meta": meta, "payload": {"count": len(results), "results": results}}), "utf-8"
    )


def run(
    settings,
    source,
    request="Data Analyst, Austin",
    titles=("Data Analyst",),
    thread="t",
    where="Austin",
    seniority=None,
    country="us",
):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    intake = fake_model(assessment(location=where, country=country, seniority=seniority))
    bundle = fake_bundle(intake, fake_model(plan_reply(titles, where)))
    return graph, graph.invoke(
        initial_state(request, settings.run_policy(), auto_approve_plan=True),
        {"configurable": {"thread_id": thread}},
        context=ScoutContext(settings=settings, llms=bundle, job_source=source),
        version="v2",
        durability="sync",
    )


def test_a_thin_city_widens_to_its_region_and_then_has_enough(settings):
    in_austin = [adzuna_result(i, location=AUSTIN) for i in range(6)]
    in_houston = [adzuna_result(100 + i, location=HOUSTON) for i in range(40)]
    record(settings.offline_dir, in_austin + in_houston)
    _, out = run(settings, OfflineSource(settings.offline_dir))
    attempts = out.value["search_attempts"]
    assert [(a.where, a.scope, a.max_days_old) for a in attempts] == [
        ("Austin", "city", 30),
        ("Austin", "city", 60),
        ("Texas", "region", 60),  # read from the area path of the Austin postings
    ]
    assert [a.relevant_after for a in attempts] == [6, 6, 46]
    assert out.value["broaden_count"] == 2
    notes = " ".join(out.value["assumptions"])
    assert "widened the area from Austin to Texas (the region of the postings found)" in notes


def test_enough_postings_never_broaden(settings):
    record(settings.offline_dir, [adzuna_result(i, location=AUSTIN) for i in range(35)])
    _, out = run(settings, OfflineSource(settings.offline_dir))
    assert out.value["broaden_count"] == 0 and len(out.value["search_attempts"]) == 1


def test_reposts_are_counted_once_and_survive_a_checkpoint_reload(settings):
    same_ad = [adzuna_result(i, company={"display_name": "Acme"}, location=AUSTIN) for i in range(3)]
    others = [adzuna_result(10 + i, location=AUSTIN) for i in range(35)]
    record(settings.offline_dir, same_ad + others)
    graph, out = run(settings, OfflineSource(settings.offline_dir), thread="reposts")
    funnel = out.value["funnel"]
    assert (funnel.unique, funnel.reposts, funnel.relevant_prescreen) == (38, 2, 36)
    # The brief's "Unique" (distinct ids less reposts) is the same population the market counts.
    assert funnel.unique - funnel.reposts == out.value["market"].distinct == 36
    reloaded = graph.get_state({"configurable": {"thread_id": "reposts"}}).values["postings"]
    assert sum(Posting.model_validate(p).repost_of is not None for p in reloaded) == 2


def test_a_fatal_error_while_broadening_stops_the_ladder(settings):
    class FailsOnSecondSearch(FakeSource):
        def search(self, query):
            if len(self.calls) == 1:
                self.calls.append(query)
                raise JobSourceAuthError("Adzuna rejected the API key (HTTP 401)")
            return super().search(query)

    source = FailsOnSecondSearch()
    _, out = run(settings, source)
    assert len(source.calls) == 2 and out.value["api_fatal"] is True
    assert out.value["broaden_count"] == 1  # the second broaden never happened


def test_a_broadened_search_stops_at_its_call_cap():
    capped = SearchPlan(
        queries=[
            JobQuery(title=t, match="title") for t in ("Data Analyst", "BI Analyst", "Reporting Analyst")
        ],
        where="Austin",
        scope="city",
        max_days_old=60,
        target_postings=150,
        max_calls=2,
    )
    source = FakeSource([Posting(id=str(i), title="Data Analyst") for i in range(120)])
    _, artifact = run_search(source, "us", capped.queries, "Austin", capped)
    assert len(source.calls) == 2  # page 1 and one more page, then the cap
    assert [q["skipped"] for q in artifact["queries"][1:]] == ["call limit for this search reached"] * 2
    assert artifact["fatal"] is False and artifact["errors"] == []  # a limit, not an error


NOW = datetime(2026, 12, 12, tzinfo=UTC)


class DatedSource(FakeSource):
    """Like Adzuna: the window filters by date, results come newest first, 50 per page."""

    def search(self, query):
        self.calls.append(query)
        cutoff = NOW - timedelta(days=query.max_days_old)
        matches = [p for p in self.postings if title_matches(query.title, p.title) and p.created >= cutoff]
        matches.sort(key=lambda p: (p.created, p.id), reverse=True)
        start = (query.page - 1) * PAGE_SIZE
        return SearchPage(total_matches=len(matches), postings=matches[start : start + PAGE_SIZE])


def dated(prefix, n, title, days_old, **extra):
    return [
        Posting(
            id=f"{prefix}{i:03d}",
            title=title,
            company=f"{prefix}-co-{i}",
            created=NOW - timedelta(days=days_old, minutes=i),
            **extra,
        )
        for i in range(n)
    ]


def test_the_count_caps_and_window_paging_work_through_the_graph(settings):
    """Entry level: 100 'Senior' ads match the title but do not count. The first search stops
    at its 3-call cap; the 60-day step starts at page 3, after the 110 ads it already has."""
    source = DatedSource(
        dated("s", 100, "Senior Data Analyst", 3)
        + dated("d", 10, "Data Analyst", 10)
        + dated("o", 60, "Data Analyst", 45)
    )
    titles = ("Data Analyst", "BI Analyst", "Reporting Analyst")
    _, out = run(settings, source, "Junior Data Analyst, Austin", titles, seniority="entry")
    first, window = out.value["search_attempts"]
    assert [q.pages for q in first.queries] == [[1, 2, 3], [], []]
    assert [q.skipped for q in first.queries[1:]] == ["call limit for this search reached"] * 2
    assert [(c.page, c.max_days_old) for c in source.calls[3:]] == [(3, 60), (4, 60)]  # no page bought twice
    assert [a.relevant_after for a in (first, window)] == [10, 70]  # Senior ads never counted
    assert out.value["broaden_count"] == 1 and out.value["funnel"].relevant_prescreen == 70


def test_an_older_copy_found_by_the_window_step_is_a_repost_and_its_salary_is_kept(settings):
    recent = Posting(
        id="new",
        title="Data Analyst",
        company="Acme",
        location="Austin",
        description="Build SQL dashboards.",
        created=NOW - timedelta(days=5),
    )
    older = recent.model_copy(
        update={
            "id": "old",
            "created": NOW - timedelta(days=40),
            "salary_min": 90000.0,
            "salary_is_predicted": False,
        }
    )
    source = DatedSource([recent, older] + dated("o", 4, "Data Analyst", 20))
    _, out = run(settings, source)
    postings = {p.id: p for p in (Posting.model_validate(x) for x in out.value["postings"])}
    assert postings["new"].repost_of == "old" and postings["old"].repost_of is None
    assert out.value["funnel"].reposts == 1
    assert [a.relevant_after for a in out.value["search_attempts"]][:2] == [
        5,
        5,
    ]  # 5, then 6 distinct minus 1


def test_a_crash_while_broadening_resumes_without_paying_twice(settings):
    live = settings.model_copy(
        update={
            "adzuna_app_id": SecretStr("test-id-1234"),
            "adzuna_app_key": SecretStr("test-key-0123456789"),
            "adzuna_min_interval_s": 0,
        }
    )
    results = [adzuna_result(i) for i in range(10)]  # Bangalore, Karnataka: thin
    crashing = PagedSession(results, crash_on=4)  # first search 2 calls, then the 60-day step crashes
    titles = ("Data Analyst", "Reporting Analyst")
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(
            live,
            AdzunaSource(live, session=crashing),
            "Data Analyst, Bangalore",
            titles,
            "crash",
            "Bangalore",
            country="in",
        )
    assert len(crashing.calls) == 4
    session = PagedSession(results)  # `scout resume` in a new process
    graph = build_graph(open_checkpointer(live.checkpoint_db))
    context = ScoutContext(
        settings=live, llms=fake_bundle(fake_model()), job_source=AdzunaSource(live, session=session)
    )
    out = graph.invoke(None, {"configurable": {"thread_id": "crash"}}, context=context, version="v2")
    searched = [
        (c["params"]["title_only"], c["params"].get("where"), c["params"]["max_days_old"])
        for c in session.calls
    ]
    assert searched == [
        ("Reporting Analyst", "Bangalore", 60),  # the page that crashed; Data Analyst's was replayed
        ("Data Analyst", "Karnataka", 60),
        ("Reporting Analyst", "Karnataka", 60),
    ]
    assert CallCounter(live.cache_dir / "adzuna_calls.json").read()["by_run"] == {"crash": 7}
    notes = out.value["assumptions"]
    assert sum("searched the last 60 days" in n for n in notes) == 1  # no step written twice
