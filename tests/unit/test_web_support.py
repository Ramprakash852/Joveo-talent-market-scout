"""The web UI's plain logic: form values become exactly what `scout run` sends on resume."""

from __future__ import annotations

from datetime import UTC, datetime

from scout.models import EvidencePosting, JobQuery, SearchPlan
from scout.web_support import (
    OTHER,
    brief_sections,
    clarification_answers,
    default_option,
    evidence_rows,
    no_math,
    plan_edits,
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


def test_the_brief_is_split_from_its_run_notes_and_the_appendix_becomes_a_table():
    markdown = "# Brief\n\nSummary\n\n## Run notes\n\nnotes\n\n## Appendix: the postings\n\n| E1 |"
    body, notes = brief_sections(markdown)
    assert body == "# Brief\n\nSummary\n\n" and notes == "## Run notes\n\nnotes\n\n"
    assert brief_sections("# no notes") == ("# no notes", "")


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
