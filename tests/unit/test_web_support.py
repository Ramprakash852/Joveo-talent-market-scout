"""The web UI's plain logic: form values become exactly what `scout run` sends on resume."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from scout.models import ConvertedPay, EvidencePosting, HiringRequest, JobQuery, QAPair, SearchPlan
from scout.web_support import (
    OTHER,
    answered_lines,
    approved_search,
    brief_sections,
    clarification_answers,
    cost_line,
    decision_lines,
    default_option,
    evidence_rows,
    headline,
    no_math,
    plan_edits,
    process_lines,
    role_card,
    run_status,
)

QUESTIONS = [
    {
        "id": "q1",
        "text": "Which engineer?",
        "options": ["Software Engineer", "Civil Engineer"],
        "default": "Software Engineer",
    },  # noqa: E501
    {"id": "q2", "text": "Which area?", "options": ["All of Texas", "Austin"], "default": "All of Texas"},
    {"id": "q3", "text": "Where is the role based?", "options": [], "default": None},
]
PLAN = SearchPlan(
    queries=[JobQuery(title=t, match="title") for t in ("Software Engineer", "Software Developer")],
    where="Texas", scope="region", max_days_old=30, target_postings=150,
)  # fmt: skip


def test_answers_are_option_numbers_free_text_or_empty_for_the_default():
    picks = {"q1": "Civil Engineer", "q2": OTHER, "q3": OTHER}
    others = {"q2": "  Houston ", "q3": ""}
    assert clarification_answers(QUESTIONS, picks, others) == {
        "answers": {"q1": "2", "q2": "Houston", "q3": ""}
    }


def test_the_radio_starts_on_the_offered_default():
    assert [default_option(q) for q in QUESTIONS] == [0, 0, 0]
    assert default_option({**QUESTIONS[0], "default": "Civil Engineer"}) == 1


def test_an_unchanged_plan_is_approved_and_edits_carry_only_what_changed():
    assert plan_edits(PLAN, "Software Engineer, Software Developer", "Texas", "region", 30) == {}
    assert plan_edits(PLAN, "Software Engineer", "Austin", "city", 60) == {
        "titles": ["Software Engineer"], "where": "Austin", "scope": "city", "max_days_old": 60,
    }  # fmt: skip
    assert plan_edits(PLAN, " , ", "  ", "region", 30) == {}  # blank fields keep the plan


def test_the_title_chips_edit_the_plan_as_the_comma_separated_text_did():
    assert plan_edits(PLAN, ["Software Engineer", "Software Developer"], "Texas", "region", 30) == {}
    assert plan_edits(
        PLAN, ["Software Engineer", " Backend Engineer ", "Backend Engineer"], "Texas", "region", 30
    ) == {"titles": ["Software Engineer", "Backend Engineer"]}
    assert plan_edits(PLAN, [], "Texas", "region", 30) == {}  # no chip left: keep the plan's titles


def test_the_brief_is_split_from_its_run_notes_and_the_appendix_becomes_a_table():
    markdown = "# Brief\n\nSummary\n\n## Run notes\n\nnotes\n\n## Appendix: the postings\n\n| E1 |"
    body, notes = brief_sections(markdown)
    assert body == "# Brief\n\nSummary\n\n" and notes == "## Run notes\n\nnotes\n\n"
    assert brief_sections("# no notes") == ("# no notes", "")
    shown_above = "# Brief\n\n> **Offline replay: 5 of the\\* saved ads**\n\n## Summary\n\n## Run notes\n"
    body, _ = brief_sections(shown_above, "Offline replay: 5 of the* saved ads")
    assert body == "# Brief\n\n## Summary\n\n"  # the page shows the banner once, above the figures


def test_evidence_rows_and_dollar_signs():
    class Fake:
        evidence = [
            EvidencePosting(
                ref="E1", id="a", title="Data Analyst", employer=None, place="Bangalore",
                posted=datetime(2026, 12, 13, tzinfo=UTC), pay=None, url=None, in_evidence=False,
                insights=[1, 3],
            )
        ]  # fmt: skip

    row = evidence_rows(Fake())[0]
    assert (row["Title"], row["Posted"], row["Insights"], row["Link"]) == (
        "Data Analyst (another level)",
        "2026-12-13",
        "1, 3",
        "",
    )  # noqa: E501
    assert no_math("$100k - $120k") == "\\$100k - \\$120k"


def test_the_progress_line_counts_one_repost_in_the_singular():
    from scout.models import Funnel
    from scout.progress import step_lines
    from tests.unit.test_framing import attempt

    def line(reposts):
        update = {"search_attempts": [attempt()], "funnel": Funnel(fetched=10, unique=5, reposts=reposts)}
        return next(
            text for text, _ in step_lines("collect_postings", update) if text.startswith("Postings so far")
        )

    assert line(1) == "Postings so far: 4 distinct (10 fetched, 1 repost); 0 match the job titles"
    assert "(10 fetched, 2 reposts)" in line(2)


# --- The cards (D94) ------------------------------------------------------------------------------
REQUEST = HiringRequest(
    role="Data Analyst", location="Bangalore", country_code="in", currency="USD", work_mode="remote"
)
SAID = [
    "Seniority: any (not specified)",
    "Work mode: remote, remembered from your earlier runs",
    "Currency: USD, remembered from your earlier runs; salaries stay in INR as the employers wrote them",
]


def test_the_role_card_shows_what_was_understood_and_where_each_value_came_from():
    card = role_card({"request": REQUEST, "assumptions": SAID})
    assert card == [
        ("Role", "Data Analyst", ""),
        ("Place", "Bangalore, India (city)", ""),
        ("Level", "any", "not specified"),
        ("Work mode", "remote", "remembered"),
        ("Currency", "USD", "remembered"),
    ]
    assert role_card({"raw_request": "Data Analyst, Bangalore"}) == [
        ("Request", "Data Analyst, Bangalore", "being read")
    ]


def snapshot(kind=None, next_=(), **values):
    interrupts = [SimpleNamespace(value={"kind": kind})] if kind else []
    return SimpleNamespace(interrupts=interrupts, next=next_, values=values)


def test_the_run_status_names_what_the_run_waits_for():
    assert run_status(snapshot("clarification")) == "Waiting for your answers"
    assert run_status(snapshot("plan_review")) == "Waiting for you to check the search"
    assert run_status(snapshot(next_=("search_jobs",))) == "Stopped: its progress is saved"
    assert run_status(snapshot(abort_reason="No postings")) == "Stopped"
    assert run_status(snapshot(brief=brief_with_band())) == "Brief ready"


def test_answered_cards_show_each_question_with_the_answer_used():
    log = [
        QAPair(round=1, question="Which engineer?", answer="Software Engineer", used_default=True),
        QAPair(round=1, question="Which area?", answer="Austin"),
    ]
    assert answered_lines({"qa_log": log}) == [
        "Which engineer? → Software Engineer (the default)",
        "Which area? → Austin",
    ]
    assert answered_lines({}) == []


def test_the_approved_search_says_who_approved_it():
    ran = {"search_plan": PLAN, "search_attempts": ["one"]}
    assert approved_search({"search_plan": PLAN}) is None  # not searched yet
    assert approved_search(ran | {"assumptions": ["Search plan reviewed and approved by the user"]}).endswith(
        "— approved by you"
    )
    edited = ran | {"assumptions": ["Search plan edited by the user (titles)"]}
    assert approved_search(edited).endswith("— edited and approved by you")
    assert approved_search(ran).endswith("approved automatically (plan review skipped)")
    assert approved_search(ran).startswith("Software Engineer")


def test_the_cost_is_shown_before_the_search_runs(settings):
    assert cost_line("offline", settings, 0) == "Free: an offline replay of saved ads, no API calls."
    live = cost_line("adzuna", settings, 13)
    assert (
        f"At most {settings.adzuna_max_calls_per_run} Adzuna API calls" in live and "made 13 so far" in live
    )


def brief_with_band(converted=None, listed=None):
    from tests.unit.test_framing import stats
    from tests.unit.test_report import brief

    base = brief()
    rec = base.recommendations.model_copy(update={"salary_band_converted": converted})
    return base.model_copy(update={"recommendations": rec, "market": stats(listed_matches=listed)})


def test_the_headline_figures_are_the_brief_own():
    figures = headline(brief_with_band())
    assert [label for label, _, _ in figures] == ["Relevant postings", "Employers", "Median pay"]
    assert figures[0][1:] == ("48", "this job at the requested level, of the 85 postings read (the evidence)")
    assert figures[1][1:] == ("43", "distinct employers among the relevant postings")
    assert figures[2][1] == "INR 1,450,000"
    assert figures[2][2].startswith("median of 5 employer-disclosed salaries, from 5 salary-covered postings")
    usd = ConvertedPay(
        currency="USD",
        low=6_492,
        median=15_683,
        high=21_100,
        rate="1 USD = 92.43 INR",
        rates_date="2026-12-11",
    )
    assert "about USD 15,700 at the ECB rates of 2026-12-11" in headline(brief_with_band(usd))[2][2]
    assert headline(brief_with_band(listed=120))[1][1] == "at least 43"  # a sampled market


WIDENED = "Only 12 postings matched the job titles (need 30): searched the last 60 days"


def test_the_decisions_card_says_when_nothing_needed_deciding():
    ran = {"search_plan": PLAN, "search_attempts": ["one"], "assumptions": []}
    first, search = decision_lines(ran)
    assert first == "No clarification or search expansion was required."
    assert search.startswith("Search: Software Engineer") and search.endswith(
        "approved automatically (plan review skipped)"
    )
    assert decision_lines({"assumptions": []}) == []  # nothing decided yet: no conclusion either


def test_the_decisions_card_lists_questions_the_search_and_any_broadening():
    asked = [QAPair(round=1, question="Which engineer?", answer="Software Engineer", used_default=True)]
    ran = {"search_plan": PLAN, "search_attempts": ["one"], "qa_log": asked, "assumptions": [WIDENED]}
    lines = decision_lines(ran)
    assert lines[0] == "Asked: Which engineer? → Software Engineer (the default)"
    assert lines[1].startswith("Search: Software Engineer")
    assert lines[2] == f"Search broadened: {WIDENED}"
    clear_but_widened = decision_lines(ran | {"qa_log": []})
    assert clear_but_widened[0] == "The request was clear: no clarifying questions were needed."
    not_widened = decision_lines(ran | {"assumptions": []})
    assert not_widened[-1] == "The search was not broadened."
    unasked = ran | {"qa_log": [], "assumptions": ["Proceeded without clarifying: two cities named"]}
    assert decision_lines(unasked)[0] == "Proceeded without clarifying: two cities named"  # not "clear"
    assert decision_lines({"abort_reason": "Adzuna does not cover Peru"}) == [
        "Stopped: Adzuna does not cover Peru"
    ]


def test_the_process_card_keeps_retrieved_relevant_read_and_data_counts_apart():
    lines = process_lines(brief_with_band())
    assert lines[0] == "Data: Live: the Adzuna API, searched on 2026-12-13."
    assert lines[1] == "Searches: 1 search, not broadened."
    twice = brief_with_band()
    twice = twice.model_copy(
        update={"run_notes": twice.run_notes.model_copy(update={"searches": twice.run_notes.searches * 3})}
    )
    assert process_lines(twice)[1] == "Searches: 3 searches (2 broadened)."
    assert [line.split(" — ")[0] for line in lines[2:]] == [
        "Fetched: 95", "Unique: 85", "Read: 85", "Relevant (the evidence): 48", "Employers: 43",
        "Salary-covered: 5", "Skill-covered: 12", "Listed (a separate count): 66",
    ]  # fmt: skip
