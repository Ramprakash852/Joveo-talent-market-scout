"""Phase 7: the search_jobs tool on its own, then through the real graph."""

from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage
from pydantic import SecretStr

from scout.errors import JobSourceAuthError, JobSourceBadRequest, JobSourceUnavailable
from scout.graph import build_graph, open_checkpointer
from scout.models import JobQuery, SearchAttempt, SearchPlan
from scout.sources.adzuna import AdzunaSource, CallCounter
from scout.sources.base import SearchPage
from scout.state import ScoutContext, initial_state
from scout.tools import run_search
from tests.fakes import (
    FakeSource,
    PagedSession,
    adzuna_result,
    assessment,
    clear_bundle,
    fake_bundle,
    fake_model,
    plan_reply,
    postings,
)

PLAN = SearchPlan(
    queries=[JobQuery(title="Data Analyst", match="title")],
    where="Bangalore",
    scope="city",
    max_days_old=30,
    target_postings=150,
)


def queries(*titles):
    return [JobQuery(title=t, match="title") for t in titles]


# --- The tool's logic, without LangGraph ------------------------------------------------------------
def test_pages_are_fetched_up_to_the_target_and_counted():
    source = FakeSource(postings(65))
    summary, artifact = run_search(source, "in", queries("Data Analyst"), "Bangalore", PLAN)
    assert [c.page for c in source.calls] == [1, 2]
    assert len(artifact["postings"]) == 65 and artifact["queries"][0]["pages"] == [1, 2]
    assert summary.startswith("65 postings from fake job source")


def test_later_titles_stop_once_the_target_is_reached():
    source = FakeSource(postings(200) + postings(30, "Reporting Analyst", "r"))
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    first, second = artifact["queries"]
    assert first["fetched"] == 150 and second["skipped"] == "target already reached"


def test_postings_found_by_two_titles_are_kept_once():
    shared = postings(5, "Data Analyst Reporting")
    source = FakeSource(shared)
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    assert len(artifact["postings"]) == 5
    assert [q["new"] for q in artifact["queries"]] == [5, 0]


def test_overlapping_pages_do_not_inflate_new():
    class Shifting(FakeSource):  # a new ad arrived between page 1 and page 2: one ad appears on both
        def search(self, query):
            page = super().search(query)
            if query.page == 2:
                return SearchPage(page.total_matches, [self.postings[49], *page.postings[:-1]])
            return page

    _, artifact = run_search(Shifting(postings(100)), "in", queries("Data Analyst"), "Bangalore", PLAN)
    [result] = artifact["queries"]
    assert (result["fetched"], result["new"], len(artifact["postings"])) == (100, 99, 99)


def test_an_outage_keeps_what_was_fetched_and_stops_searching():
    outage = JobSourceUnavailable("Adzuna had a server error (HTTP 503)")
    source = FakeSource(postings(120) + postings(10, "Reporting Analyst", "r"), fail={2: outage})
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    assert len(artifact["postings"]) == 50 and artifact["queries"][0]["error"].endswith("(HTTP 503)")
    assert artifact["fatal"] is True and len(source.calls) == 2  # the API just failed twice: stop
    assert artifact["queries"][1]["skipped"] == "stopped after an earlier error"


def test_an_unknown_market_stops_after_one_call():
    from scout.errors import JobSourceError

    source = FakeSource(fail={1: JobSourceError("Adzuna does not know this search (HTTP 404)")})
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    assert artifact["fatal"] is True and len(source.calls) == 1


def test_a_rejected_query_skips_only_itself():
    class RejectsOne(FakeSource):
        def search(self, query):
            if query.title == "Data Analyst":
                raise JobSourceBadRequest("Adzuna rejected the search (HTTP 400)")
            return super().search(query)

    source = RejectsOne(postings(10, "Reporting Analyst", "r"))
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    assert artifact["fatal"] is False and len(artifact["postings"]) == 10


def test_a_fatal_error_stops_the_remaining_titles():
    source = FakeSource(postings(10), fail={1: JobSourceAuthError("Adzuna rejected the API key (HTTP 401)")})
    _, artifact = run_search(source, "in", queries("Data Analyst", "Reporting Analyst"), "Bangalore", PLAN)
    assert artifact["fatal"] is True and len(source.calls) == 1
    assert artifact["queries"][1]["skipped"] == "stopped after an earlier error"
    assert artifact["errors"] == ["'Data Analyst': Adzuna rejected the API key (HTTP 401)"]


# --- Through the real graph ---------------------------------------------------------------------------
def run_graph(settings, source, planner_titles=("Data Analyst",), thread="t"):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    bundle = fake_bundle(fake_model(assessment()), fake_model(plan_reply(planner_titles)))
    context = ScoutContext(settings=settings, llms=bundle, job_source=source)
    out = graph.invoke(
        initial_state("Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True),
        {"configurable": {"thread_id": thread}},
        context=context,
        version="v2",
        durability="sync",
    )
    return graph, out


def test_the_approved_plan_is_executed_and_collected(settings):
    source = FakeSource(postings(40) + postings(12, "Reporting Analyst", "r"))
    _, out = run_graph(settings, source, ("Data Analyst", "Reporting Analyst"))
    state = out.value
    assert len(state["postings"]) == 52
    [attempt] = state["search_attempts"]
    assert isinstance(attempt, SearchAttempt) and attempt.source == "fake job source"
    assert [(q.title, q.fetched) for q in attempt.queries] == [
        ("Data Analyst", 40),
        ("Reporting Analyst", 12),
    ]
    assert (state["funnel"].fetched, state["funnel"].unique) == (52, 52)
    assert {c.country for c in source.calls} == {"in"}  # from the validated request, not the model


def test_the_funnel_counts_overlap_as_fetched_but_not_unique(settings):
    source = FakeSource(postings(35, "Data Analyst Reporting"))  # every ad matches both titles
    _, out = run_graph(settings, source, ("Data Analyst", "Reporting Analyst"))
    funnel = out.value["funnel"]
    assert (funnel.fetched, funnel.unique) == (70, 35)


def test_a_thin_market_climbs_the_ladder_and_each_search_runs_once(settings):
    source = FakeSource(postings(5))  # too few: the router broadens twice
    _, out = run_graph(settings, source)
    state = out.value
    assert state["broaden_count"] == 2
    # Look further back, then the place: these postings carry no area path, so no region is
    # known and the place step goes to the whole country.
    assert [(c.where, c.scope, c.max_days_old) for c in source.calls] == [
        ("Bangalore", "city", 30),
        ("Bangalore", "city", 60),
        ("India", "country", 60),
    ]
    tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_results] == [f"search-plan-{n}-call" for n in range(3)]  # once each
    assert [a.relevant_after for a in state["search_attempts"]] == [5, 5, 5]
    notes = " ".join(state["assumptions"])
    assert "Only 5 postings matched the job titles (need 30): searched the last 60 days" in notes
    assert "searched all of India (its region is not known)" in notes
    assert state["search_plan"].max_calls == 2  # a broadened search has its own call cap


def test_a_fatal_api_error_stops_broadening_and_is_recorded(settings):
    source = FakeSource(fail={1: JobSourceAuthError("Adzuna rejected the API key (HTTP 401)")})
    _, out = run_graph(settings, source)
    assert out.value["api_fatal"] is True and out.value.get("broaden_count", 0) == 0
    assert out.value["fetch_errors"] == ["'Data Analyst': Adzuna rejected the API key (HTTP 401)"]


def test_a_bug_in_the_tool_stops_the_run_where_it_can_be_resumed(settings):
    class Broken(FakeSource):
        def search(self, query):
            raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):  # handle_tool_errors=False: bugs are not fed to the model
        run_graph(settings, Broken())
    reopened = build_graph(open_checkpointer(settings.checkpoint_db))
    snapshot = reopened.get_state({"configurable": {"thread_id": "t"}})
    assert snapshot.next == ("fetch_postings",) and len(snapshot.values["messages"]) == 1  # plan, no result


def test_resuming_a_search_that_crashed_partway_pays_for_no_page_twice(settings):
    """A crash (or Ctrl+C) inside the search leaves no tool result, so resume re-runs the tool.
    The live source replays this run's recorded pages, and the run's budget is read from disk."""
    live = settings.model_copy(
        update={
            "adzuna_app_id": SecretStr("test-id-1234"),
            "adzuna_app_key": SecretStr("test-key-0123456789"),
            "adzuna_min_interval_s": 0,
        }
    )
    results = [adzuna_result(i) for i in range(120)]  # 3 pages: 50 + 50 + 20
    crashing = PagedSession(results, crash_on=3)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_graph(live, AdzunaSource(live, session=crashing), thread="crash")
    assert len(crashing.calls) == 3

    session = PagedSession(results)  # `scout resume`: a new process builds a new source
    graph = build_graph(open_checkpointer(live.checkpoint_db))
    context = ScoutContext(
        settings=live, llms=fake_bundle(fake_model()), job_source=AdzunaSource(live, session=session)
    )
    out = graph.invoke(None, {"configurable": {"thread_id": "crash"}}, context=context, version="v2")
    assert [c["url"].rsplit("/", 1)[1] for c in session.calls] == ["3"]  # pages 1 and 2 were replayed
    assert len(out.value["postings"]) == 120
    assert CallCounter(live.cache_dir / "adzuna_calls.json").read()["by_run"] == {"crash": 4}


def test_collected_postings_survive_a_restart(settings):
    run_graph(settings, FakeSource(postings(35)), thread="restart")
    reopened = build_graph(open_checkpointer(settings.checkpoint_db))
    state = reopened.get_state({"configurable": {"thread_id": "restart"}}).values
    assert len(state["postings"]) == 35 and isinstance(state["search_attempts"][0], SearchAttempt)


def test_clear_bundle_still_works_with_an_empty_source(settings):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    out = graph.invoke(
        initial_state("Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True),
        {"configurable": {"thread_id": "empty"}},
        context=ScoutContext(settings=settings, llms=clear_bundle(), job_source=FakeSource()),
        version="v2",
    )
    assert out.value["postings"] == [] and out.value["search_attempts"][0].queries[0].total_matches == 0


# --- Sampled markets: Adzuna's own 7-day count (D88) -----------------------------------------
class CountingSource(FakeSource):
    """Answers a 7-day search with Adzuna's count only, like a market bigger than what we read."""

    def __init__(self, postings, recent=120, fail_recent=None):
        super().__init__(postings)
        self.recent, self.fail_recent = recent, fail_recent

    def search(self, query):
        if query.max_days_old == 7:
            self.calls.append(query)
            if self.fail_recent:
                raise self.fail_recent
            return SearchPage(total_matches=self.recent, postings=postings(50, prefix="new"))
        return super().search(query)


SAMPLED_PLAN = PLAN.model_copy(update={"target_postings": 100, "max_calls": 2})


def test_a_sampled_market_asks_adzuna_for_its_7_day_count_once():
    source = CountingSource(postings(300))
    _, artifact = run_search(
        source, "in", queries("Data Analyst"), "Bangalore", SAMPLED_PLAN, count_recent=True
    )
    first = artifact["queries"][0]
    assert (first["total_matches"], first["fetched"], first["recent_matches"]) == (300, 100, 120)
    assert [q.max_days_old for q in source.calls] == [30, 30, 7]  # outside the page cap of 2
    assert not any(p["id"].startswith("new") for p in artifact["postings"])  # the count's ads are not added


def test_no_count_when_everything_was_read_or_not_asked():
    small = CountingSource(postings(40))
    _, artifact = run_search(
        small, "in", queries("Data Analyst"), "Bangalore", SAMPLED_PLAN, count_recent=True
    )
    assert artifact["queries"][0]["recent_matches"] is None and len(small.calls) == 1
    big = CountingSource(postings(300))
    run_search(big, "in", queries("Data Analyst"), "Bangalore", SAMPLED_PLAN)  # a broadened search
    assert [q.max_days_old for q in big.calls] == [30, 30]


def test_a_failed_count_keeps_the_pages_and_says_so():
    source = CountingSource(postings(300), fail_recent=JobSourceUnavailable("Adzuna did not answer twice"))
    _, artifact = run_search(
        source, "in", queries("Data Analyst"), "Bangalore", SAMPLED_PLAN, count_recent=True
    )
    assert len(artifact["postings"]) == 100 and artifact["queries"][0]["recent_matches"] is None
    assert artifact["errors"] == ["'Data Analyst' (count of the last 7 days): Adzuna did not answer twice"]
    assert artifact["fatal"]
