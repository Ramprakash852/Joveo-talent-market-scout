"""Phase 11 through the real graph: Python frames, the LLM writes, Python checks and renders."""

from __future__ import annotations

import re

from scout.analysis.postings import fold
from scout.graph import build_graph, open_checkpointer
from scout.models import Brief, Posting
from scout.report import all_values
from scout.sources.base import PAGE_SIZE, SearchPage
from scout.state import ScoutContext, initial_state
from tests.fakes import (
    FakeSource,
    assessment,
    failing_model,
    fake_bundle,
    fake_model,
    plan_reply,
    reading_model,
    tool_reply,
)

GOOD = {
    "summary": "{role} employers in {place} are hiring: {evidence} of the {read} postings are this job. "
    "None of them show pay.",
    "insights": [
        {"fact": "demand", "text": "{employers} employers posted this job, so expect competition for hires."},
        {"fact": "pay", "text": "No posting shows a salary, so pay will be negotiated."},
        {"fact": "titles", "text": "Use the title employers use most: {common_titles}."},
    ],
    "job_title": "Data Analyst",
    "outlook_reason": "{employers_30d} employers posted this job in the last {pace_window}.",
}
BAD = GOOD | {"summary": "There are 45 postings in Bangalore. Pay is hidden."}


def postings(n, prefix="p", area=("India", "Karnataka", "Bangalore")):
    return [
        Posting(id=f"{prefix}{i:03d}", title="Data Analyst", company=f"{prefix} Co {i}", area=list(area))
        for i in range(n)
    ]


def run(settings, source, brief_model, thread="t"):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    bundle = fake_bundle(fake_model(assessment()), fake_model(plan_reply()), reading_model(), brief_model)
    start = initial_state("Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True)
    return graph.invoke(
        start,
        {"configurable": {"thread_id": thread}},
        context=ScoutContext(settings=settings, llms=bundle, job_source=source),
        version="v2",
        durability="sync",
    ).value


def draft_reply(args):
    return tool_reply("BriefDraft", args, "brief")


def test_a_valid_draft_becomes_the_brief_with_python_numbers(settings):
    writer = fake_model(draft_reply(GOOD))
    out = run(settings, FakeSource(postings(45)), writer)
    brief: Brief = out["brief"]
    assert out["brief_source"] == "llm" and out["brief_attempts"] == 1
    assert brief.summary.startswith("Data Analyst employers in Bangalore are hiring: 45 of the 45 postings")
    assert brief.insights[0].text == "45 employers posted this job, so expect competition for hires."
    assert (brief.insights[0].confidence, brief.insights[0].postings) == ("high", 45)
    assert brief.hiring_outlook.label == "Competitive"  # 45 employers; undated ads count as recent
    prompt = writer.prompts[0][-1].content
    assert "<facts>" in prompt and "[demand] Demand and volume: high confidence" in prompt
    assert "## Hiring outlook: Competitive" in out["brief_markdown"]


def test_a_rejected_draft_is_rewritten_once_with_the_problems(settings):
    writer = fake_model(draft_reply(BAD), draft_reply(GOOD))
    out = run(settings, FakeSource(postings(45)), writer)
    assert out["brief_source"] == "llm" and out["brief_attempts"] == 2
    retry = writer.prompts[1][-1].content
    assert "It was rejected because" in retry and "summary: digits outside placeholders" in retry
    assert "There are 45 postings" in retry  # the model sees its own rejected draft


def test_a_draft_rejected_twice_falls_back_to_the_template(settings):
    out = run(settings, FakeSource(postings(45)), fake_model(draft_reply(BAD), draft_reply(BAD)))
    brief: Brief = out["brief"]
    assert out["brief_source"] == "template" and brief.written_by == "template"
    assert brief.run_notes.notes[0].startswith(
        "The LLM's draft failed Python's checks twice (summary: digits"
    )
    assert brief.summary.startswith(
        "45 of the 45 postings read are relevant Data Analyst postings in Bangalore"
    )
    assert "Too few of them disclose pay for a salary band (0 do); 0 name a skill." in brief.summary


def test_every_brief_model_down_still_gives_a_complete_brief_without_retrying(settings):
    down = failing_model()
    out = run(settings, FakeSource(postings(45)), down)
    assert out["brief_source"] == "template" and out["brief_attempts"] == 1
    assert down.calls == 1  # one model, one try: asking again would not help
    assert out["brief"].run_notes.notes[0] == (
        "Every brief model was unavailable, so the words come from Python's templates."
    )


def test_no_postings_means_no_llm_call_and_an_honest_brief(settings):
    writer = fake_model()  # no scripted answer: calling it would fail the test
    out = run(settings, FakeSource([]), writer)
    brief: Brief = out["brief"]
    assert writer.prompts == []
    assert brief.evidence_status == "none" and brief.insights == []
    assert brief.banner.startswith("No postings for this job were found after 3 searches")
    assert "No findings: there were no postings for this job." in out["brief_markdown"]


class PlaceSource(FakeSource):
    """Filters by place, as Adzuna does: a posting matches when its area path names the place."""

    def search(self, query):
        self.calls.append(query)
        place = fold(query.where.split(",")[0]).strip()
        found = [p for p in self.postings if place in {fold(a) for a in p.area}]
        start = (query.page - 1) * PAGE_SIZE
        return SearchPage(total_matches=len(found), postings=found[start : start + PAGE_SIZE])


def test_a_widened_place_shows_the_place_itself_and_judges_the_outlook_there(settings):
    source = PlaceSource(postings(10) + postings(25, "m", ("India", "Karnataka", "Mysore")))
    out = run(settings, source, failing_model())
    attempts = out["search_attempts"]
    assert [a.where for a in attempts] == ["Bangalore", "Bangalore", "Karnataka"]  # window, then region
    frame = out["brief_frame"]
    local = next(f for f in frame.facts if f.id == "local")
    assert (local.values["local_evidence"], local.values["evidence"]) == ("10", "35")
    assert frame.outlook.values["employers_30d"] == "10"  # Bangalore's employers, not Karnataka's 35
    demand = next(f for f in frame.facts if f.id == "demand")
    assert demand.confidence == "medium" and "wider area" in demand.basis


# --- Phase 12: the evidence trail through the graph ------------------------------------------
NUMBER = re.compile(r"\d[\d,.]*%?")


def test_every_number_in_the_words_is_one_of_pythons_values_and_the_audit_passes(settings):
    out = run(settings, FakeSource(postings(45)), fake_model(draft_reply(GOOD)))
    brief: Brief = out["brief"]
    values = {f.rstrip(".,") for v in all_values(out["brief_frame"]).values() for f in NUMBER.findall(v)}
    words = [brief.summary, brief.hiring_outlook.reason, *(i.text for i in brief.insights)]
    for text in words:
        for figure in NUMBER.findall(text):
            assert figure.rstrip(".,") in values, (figure, text)
    assert brief.audit.problems == [] and brief.audit.checked > 20
    assert [e.ref for e in brief.evidence] == [f"E{i}" for i in range(1, 46)]
    assert "**Audit:** " in out["brief_markdown"] and "| E45 |" in out["brief_markdown"]
    assert "[Jobs](https://www.adzuna.in/) by Adzuna" in out["brief_markdown"]


def test_a_widened_run_passes_the_audit_too(settings):
    source = PlaceSource(postings(10) + postings(25, "m", ("India", "Karnataka", "Mysore")))
    out = run(settings, source, failing_model())
    assert out["brief"].audit.problems == []


def test_an_audit_mismatch_is_shown_in_the_brief_never_hidden(settings):
    from scout.nodes.brief import render_brief

    out = run(settings, FakeSource(postings(45)), fake_model(draft_reply(GOOD)))
    state = dict(out)
    state["market"] = out["market"].model_copy(update={"employers": 44})  # a counting bug
    broken = render_brief(state)
    assert any(p.startswith("employers: the brief has 44") for p in broken["brief"].audit.problems)
    assert (
        "**Audit: 1 of " in broken["brief_markdown"]
        and "figures do not match their postings**" in broken["brief_markdown"]
    )
    clean = out["brief_markdown"]
    assert clean.index("[Jobs](https://www.adzuna.in/) by Adzuna") < clean.index(
        "## Summary"
    )  # credited up top


# --- Phase 13: a failed job search is reported as such, never as an empty market --------------
def test_a_job_search_that_fails_outright_gives_an_honest_brief_without_an_llm_call(settings):
    from scout.errors import JobSourceError

    writer = fake_model()  # must not be called: there is nothing to write about
    source = FakeSource(postings(45), fail={1: JobSourceError("the Adzuna quota is used up")})
    out = run(settings, source, writer)
    brief: Brief = out["brief"]
    assert out["api_fatal"] and writer.prompts == []
    assert len(source.calls) == 1  # fatal: no further titles, no broadening
    assert brief.banner == (
        "The job search failed before finding any postings: 'Data Analyst': the Adzuna quota is used up. "
        "This brief has no market evidence; that does not mean there are no such jobs."
    )
    assert "Search problem: 'Data Analyst': the Adzuna quota is used up" in brief.run_notes.notes


def test_a_job_search_that_stops_partway_keeps_its_postings_and_says_so(settings):
    from scout.errors import JobSourceError

    source = FakeSource(postings(60), fail={2: JobSourceError("Adzuna did not answer twice")})
    out = run(settings, source, fake_model(draft_reply(GOOD)))
    brief: Brief = out["brief"]
    assert brief.market.evidence == 50  # page 1 was kept
    assert brief.banner.startswith(
        "The job search stopped early: 'Data Analyst': Adzuna did not answer twice."
    )
    assert brief.audit.problems == []


def test_a_sampled_market_gets_adzunas_counts_through_the_graph(settings):
    from tests.integration.test_search_tool import CountingSource

    source = CountingSource(postings(300), recent=180)
    out = run(settings, source, failing_model())
    first = out["search_attempts"][0].queries[0]
    assert (first.total_matches, first.fetched, first.recent_matches) == (300, 150, 180)
    assert [q.max_days_old for q in source.calls].count(7) == 1
    market = out["market"]
    assert (market.share_last_7_days, market.listed_matches) == (0.6, 300)
    brief: Brief = out["brief"]
    assert brief.banner.startswith("Sampled: we read 150 of the 300 ads Adzuna lists")
    assert "Data Analyst: 150 of 300 (180 in the last 7 days, Adzuna's count)" in out["brief_markdown"]
    assert brief.audit.problems == []


def test_only_the_first_search_asks_for_the_7_day_count(settings):
    """A sampled first search with no postings at the requested level broadens twice: one count only."""
    from tests.integration.test_search_tool import CountingSource

    juniors = [Posting(id=f"j{i:03d}", title="Junior Data Analyst", company=f"Co {i}") for i in range(300)]
    source = CountingSource(juniors, recent=100)
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    bundle = fake_bundle(
        fake_model(assessment(seniority="senior")), fake_model(plan_reply()), reading_model()
    )
    start = initial_state("Senior Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True)
    out = graph.invoke(
        start, {"configurable": {"thread_id": "count-once"}},
        context=ScoutContext(settings=settings, llms=bundle, job_source=source), version="v2",
    ).value  # fmt: skip
    assert len(out["search_attempts"]) == 3  # broadened twice
    assert [q.max_days_old for q in source.calls].count(7) == 1


def test_a_broadened_30_day_search_does_not_count_again(settings):
    """With no longer window to try, broadening widens the place at 30 days: still one count only."""
    from tests.integration.test_search_tool import CountingSource

    settings = settings.model_copy(update={"broaden_days_old": 30})
    juniors = [Posting(id=f"j{i:03d}", title="Junior Data Analyst", company=f"Co {i}") for i in range(300)]
    source = CountingSource(juniors, recent=100)
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    bundle = fake_bundle(
        fake_model(assessment(seniority="senior")), fake_model(plan_reply()), reading_model()
    )
    start = initial_state("Senior Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True)
    out = graph.invoke(
        start, {"configurable": {"thread_id": "count-once-30"}},
        context=ScoutContext(settings=settings, llms=bundle, job_source=source), version="v2",
    ).value  # fmt: skip
    assert {a.max_days_old for a in out["search_attempts"]} == {30} and len(out["search_attempts"]) > 1
    assert [q.max_days_old for q in source.calls].count(7) == 1
