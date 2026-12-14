"""Python's checks on the LLM's draft, the template brief, and the rendered output."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest

from scout.analysis.framing import build_facts, frame_brief
from scout.models import (
    AuditResult,
    BriefDraft,
    Funnel,
    InsightDraft,
    MarketStats,
    QAPair,
    RunNotes,
)
from scout.report import (
    OTHER_FINDINGS,
    check_draft,
    compose,
    fill,
    insight_group,
    md,
    template_draft,
    to_markdown,
)
from tests.unit.test_framing import POLICY, REQUEST, attempt, offline, stats

FRAME = frame_brief(REQUEST, POLICY, stats(), None, [attempt()])
NOW = datetime(2026, 12, 13, tzinfo=UTC)
CLEAN = AuditResult(checked=0, problems=[])


def draft(**changes) -> BriefDraft:
    good = dict(
        summary="{role} hiring in {place} is busy: {evidence} of the {read} postings are this job. "
        "Pay is rarely shown.",
        insights=[
            InsightDraft(fact="demand", text="{employers} employers are hiring, so expect competition."),
            InsightDraft(
                fact="pay", text="Directional: only {pay_n} disclosed salaries, from {pay_low} to {pay_high}."
            ),
            InsightDraft(fact="skills", text="Lead the ad with {top_skills}, a directional signal."),
        ],
        job_title="senior data analyst",
        outlook_reason="{employers_30d} employers posted this job in the last {pace_window}.",
    )  # fmt: skip
    return BriefDraft(**(good | changes))


# --- D96: one name per posting population; the summary is sized by the relevant postings ---------
def test_a_summary_without_the_relevant_postings_count_is_sent_back():
    problems = check_draft(
        draft(summary="{role} hiring in {place} is busy. {employers} employers post."), FRAME
    )
    assert any("give the number of relevant postings, {evidence}" in p for p in problems), problems


def test_a_summary_sized_by_the_listed_count_is_sent_back():
    summary = "{listed} ads name {role}; {evidence} of the {read} read are this job. Pay is rarely shown."
    problems = check_draft(draft(summary=summary), FRAME)
    assert any("{listed} counts ads before duplicates were removed" in p for p in problems), problems


def test_a_high_confidence_finding_is_stated_plainly_and_a_low_one_may_be_hedged():
    assert next(f for f in FRAME.facts if f.id == "demand").confidence == "high"
    problems = check_draft(
        draft(insights=insight("demand", "Directional: {employers} employers hire.")), FRAME
    )
    assert any("a hedge on a high-confidence finding" in p for p in problems), problems
    assert check_draft(draft(), FRAME) == []  # its pay insight (low confidence) says "Directional"


def test_listed_is_never_written_as_the_total_the_relevant_postings_are_part_of():
    text = "Adzuna lists {listed} ads for {role}, of which {evidence} are relevant."
    problems = check_draft(draft(insights=insight("demand", text)), FRAME)
    assert any("{listed} and {evidence} in one sentence" in p for p in problems), problems
    apart = "Adzuna lists {listed} ads for {role}. Separately, {evidence} of the {read} read are relevant."
    assert check_draft(draft(insights=insight("demand", apart)), FRAME) == []


def test_the_brief_prompt_names_each_population_once():
    from scout.prompts import BRIEF_SYSTEM

    for name in (
        "{evidence} = relevant postings",
        "{read} = postings read",
        "{salary_covered}",
        "{skill_covered}",
    ):
        assert name in BRIEF_SYSTEM
    assert "never by {listed}" in BRIEF_SYSTEM


@pytest.mark.parametrize(
    ("summary", "word"),
    [
        ("{evidence} of the {read} postings are this job; hard to fill. Pay is rare.", "hard to fill"),
        ("{evidence} of the {read} postings are this job, a favourable market. Pay is rare.", "favourable"),
    ],
)  # fmt: skip
def test_a_summary_may_not_give_the_market_a_second_outlook_label(summary, word):
    assert FRAME.outlook.label == "Competitive"
    problems = check_draft(draft(summary=summary), FRAME)
    assert any(f"'{word}' is the word of another outlook label" in p for p in problems), problems


def test_the_final_labels_own_word_is_fine_and_the_reason_may_name_the_base():
    summary = "{evidence} of the {read} postings are this job: a competitive market. Pay is rarely shown."
    assert check_draft(draft(summary=summary), FRAME) == []
    reason = "{employers_30d} employers would make it Favourable, but more posted in the last {pace_window}."
    assert not any("another outlook label" in p for p in check_draft(draft(outlook_reason=reason), FRAME))


def test_an_insight_may_not_give_the_market_a_second_outlook_label():
    text = "{employers} employers are hiring, so it is hard to fill."
    problems = check_draft(draft(insights=insight("demand", text)), FRAME)
    assert any(p.startswith("insight 1 (demand): 'hard to fill'") for p in problems), problems


def insight(fact: str, text: str) -> list[InsightDraft]:
    return [InsightDraft(fact=fact, text=text), *draft().insights[1:]]


def test_a_good_draft_passes():
    assert check_draft(draft(), FRAME) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"summary": "There are 48 postings. Pay is rare."}, "summary: digits outside placeholders"),
        ({"summary": "About half are senior. Pay is rare."}, "summary: number words (half)"),
        ({"summary": "Twenty employers hire. Pay is rare."}, "summary: number words (twenty)"),
        ({"summary": "Busy market."}, "summary: 1 sentences; write 2-3"),
        ({"summary": "{salary} is high. Pay is rare."}, "summary: unknown placeholders {salary}"),
        (
            {"summary": "{0.__class__} leaks. Pay is rare."},
            "summary: a curly brace that is not a placeholder",
        ),
        (
            {"insights": insight("demand", "Pay is {pay_low}.")},
            "insight 1 (demand): unknown placeholders {pay_low}",
        ),
        ({"insights": insight("salary", "Pay is low.")}, "insight 1: unknown fact id 'salary'"),
        (
            {"insights": insight("demand", "In the few postings that say, {employers} employers hire.")},
            "insight 1 (demand): 'in the few postings that say' fits only what postings state",
        ),
        ({"insights": insight("pay", "Pay is rare.")}, "insight 2: fact 'pay' is already used"),
        ({"insights": draft().insights[:2]}, "insights: 2 given; give 3-6"),
        ({"job_title": "Data Wizard"}, "job_title: 'Data Wizard' is not one of the options"),
        (
            {"outlook_reason": "Many employers. Fast pace."},
            "outlook_reason: write exactly one short sentence",
        ),
        ({"outlook_reason": "{pay_low} is low."}, "outlook_reason: unknown placeholders {pay_low}"),
    ],
)
def test_each_rule_names_the_problem_for_the_llm(changes, problem):
    problems = check_draft(draft(**changes), FRAME)
    assert any(p.startswith(problem) for p in problems), problems


def test_one_is_not_a_number_word():
    assert check_draft(draft(summary="One employer leads. {evidence} postings in all."), FRAME) == []


def test_fill_is_a_lookup_not_str_format():
    values = {"evidence": "48"}
    assert fill("{evidence} of {read}", values) == "48 of {read}"
    assert fill("{0.__class__} {evidence.real}", values) == "{0.__class__} {evidence.real}"


# --- The template brief: always valid, for every kind of run ---------------------------------
@pytest.mark.parametrize(
    "frame",
    [
        FRAME,
        frame_brief(REQUEST, POLICY, stats(evidence=12, salary=None, skills_named_in=0, skills=[]), None, []),
        frame_brief(REQUEST, POLICY, MarketStats(), None, [attempt()]),
        frame_brief(REQUEST, POLICY, stats(), stats(evidence=20, employers=18), [attempt()]),
        frame_brief(
            REQUEST.model_copy(update={"seniority": "senior"}), POLICY, stats(top_employers=[]), None, []
        ),
        frame_brief(REQUEST, POLICY, stats(), None, [offline(attempt(listed=1289, fetched=150, recent=550))]),
        frame_brief(REQUEST, POLICY, MarketStats(), None, [offline(attempt(listed=0))]),
    ],
    ids=["sufficient", "thin", "none", "widened", "senior", "offline-sampled", "offline-none"],
)
def test_the_template_draft_passes_the_same_checks(frame):
    assert check_draft(template_draft(frame), frame) == []


# --- The final brief -------------------------------------------------------------------------
def notes() -> RunNotes:
    return RunNotes(
        questions=[QAPair(round=1, question="Which kind of engineer?", answer="Software", used_default=True)],
        assumptions=["Work mode: any (not specified)"],
        searches=[attempt()],
        funnel=Funnel(fetched=95, unique=89, reposts=4),
        postings_analysed=85,
        postings_not_read=0,
        notes=["a note"],
    )


def brief(the_draft=None, market=None):
    return compose(
        request=REQUEST, frame=FRAME, draft=the_draft or draft(), written_by="gemini-test",
        market=market or stats(), notes=notes(), generated_at=NOW, postings={}, audit=CLEAN,
    )  # fmt: skip


def test_confidence_counts_and_ids_come_from_python_not_the_llm():
    result = brief()
    pay = result.insights[1]
    assert pay.text == "Directional: only 5 disclosed salaries, from INR 600,000 to INR 1,950,000."
    assert (pay.topic, pay.confidence, pay.postings, pay.evidence_ids) == (
        "Pay",
        "low",
        5,
        ["s1", "s2", "s3", "s4", "s5"],
    )
    assert result.recommendations.job_title == "Senior Data Analyst"  # the option's own spelling
    assert result.hiring_outlook.label == "Competitive" and result.hiring_outlook.reason.startswith(
        "42 employers"
    )
    assert result.summary.startswith("Data Analyst hiring in Bangalore is busy: 48 of the 85 postings")


def test_the_json_round_trips():
    result = brief()
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_the_markdown_has_every_required_section():
    text = to_markdown(brief())
    for heading in (
        "## Summary",
        "## Hiring outlook: Competitive",
        "## Insights",
        "## Recommendations",
        "## Run notes",
    ):
        assert heading in text
    assert (
        "### Demand & volume\n\n- **1.** 43 employers are hiring, so expect competition.  \n"
        "  _Demand and volume · **high** confidence" in text
    )
    assert "- Which kind of engineer? → Software (the default)" in text
    assert "_Suggestions drawn from the figures above, for you to judge: not market facts._" in text
    assert (
        "**Suggested salary band:** INR 600,000 to INR 1,950,000 a year (full range of 5 employer-disclosed"
        in text
    )
    assert "**Suggested job title:**" in text and "**Top skills to prioritise:**" in text
    assert "- **Base outlook:** Competitive. 42 employers posted this job in Bangalore" in text
    assert "- **Final outlook:** Competitive." in text and "MVP heuristic" in text
    notes = text[text.index("## Run notes") :]
    for part in ("**Data:** Live: the Adzuna API", "**Searches**", "**Search expansions**", "**Postings**",
                 "**Assumptions**", "**Limitations and notes**"):  # fmt: skip
        assert part in notes


def grouped(text: str) -> list[str]:
    """The insight groups and the insight numbers under each, in the order shown."""
    body = text[text.index("## Insights") : text.index("## Recommendations")]
    return re.findall(r"^### (.+)$|^- \*\*(\d+)\.\*\*", body, re.MULTILINE)


def test_insights_are_grouped_by_what_they_are_about_and_keep_their_numbers():
    pay_first = draft(insights=[*draft().insights[1:], draft().insights[0]])  # pay, skills, demand
    text = to_markdown(brief(pay_first))
    assert grouped(text) == [
        ("Demand & volume", ""), ("", "3"), ("Compensation", ""), ("", "1"), ("Skills", ""), ("", "2")
    ]  # fmt: skip
    assert "### Seniority" not in text  # no insight about it: no empty section


def test_every_topic_the_facts_can_have_has_a_group():
    rich = stats(
        work_mode_mix={"unknown": 40, "remote": 5, "hybrid": 3}, recent_matches=20, listed_matches=66,
        share_last_7_days=0.3,
    )  # fmt: skip
    local = stats(evidence=10, employers=8)
    topics = {f.topic for f in build_facts(REQUEST, POLICY, rich, local, [attempt()])}
    assert {"Pay", "Skills", "Seniority", "Work mode", "The requested place alone"} <= topics
    assert all(insight_group(t) != OTHER_FINDINGS for t in topics)
    assert insight_group("Something new") == OTHER_FINDINGS


def test_thin_salary_evidence_is_flagged_above_the_pay_insight():
    text = to_markdown(brief())  # the pay insight rests on 5 salaries: low confidence
    warning = text.index(
        "> **Thin salary evidence** (5 salary-covered postings of the 48 relevant (partial))"
    )
    assert text.index("### Compensation") < warning < text.index("- **2.** Directional: only 5")
    solid = brief()
    pay = solid.insights[1].model_copy(update={"confidence": "medium"})
    solid = solid.model_copy(update={"insights": [solid.insights[0], pay, solid.insights[2]]})
    assert "Thin salary evidence" not in to_markdown(solid)


def test_a_broadened_search_is_listed_as_an_expansion_not_an_assumption():
    widened = "Only 12 postings matched the job titles (need 30): searched the last 60 days"
    run = notes().model_copy(
        update={"searches": [attempt(), attempt(n=1, days=60)], "assumptions": ["Work mode: any", widened]}
    )
    result = brief().model_copy(update={"run_notes": run})
    text = to_markdown(result)
    expansions = text[text.index("**Search expansions**") : text.index("**Postings**")]
    assumptions = text[text.index("**Assumptions**") : text.index("**Limitations and notes**")]
    assert widened in expansions and widened not in assumptions and "Work mode: any" in assumptions
    assert "- Search 1: Bangalore (city), last 30 days" in text  # the first search is not an expansion
    assert "- Search 2 (broadened): Bangalore (city), last 60 days" in text
    assert "- None: the search was not broadened." in to_markdown(brief())


def test_text_from_postings_and_the_llm_cannot_inject_markup():
    sneaky = draft(summary="[Click](https://evil.example) for **{evidence}** jobs. <b>Pay</b> is rare.")
    text = to_markdown(brief(sneaky))
    assert r"\[Click\](https://evil.example) for \*\*48\*\* jobs. \<b\>Pay\</b\> is rare." in text
    assert md("Acme_Corp #1 | *x*") == r"Acme\_Corp \#1 \| \*x\*"


def test_thin_evidence_shows_the_banner_first():
    thin = frame_brief(REQUEST, POLICY, stats(evidence=12), None, [attempt(relevant=14)])
    result = compose(
        request=REQUEST, frame=thin, draft=template_draft(thin), written_by="template",
        market=stats(evidence=12), notes=notes(), generated_at=NOW, postings={}, audit=CLEAN,
    )  # fmt: skip
    text = to_markdown(result)
    assert text.index("> **Insufficient evidence") < text.index("## Summary")


# --- Rules learned from the live eval (docs/evals/brief.md) ----------------------------------
@pytest.mark.parametrize(
    "summary",
    [
        "Many employers hire, so candidates have options. {evidence} postings in all.",
        "Applicants are scarce here. {evidence} postings in all.",
        "The talent pool is deep. {evidence} postings in all.",
    ],
)
def test_words_about_candidates_are_rejected(summary):
    problems = check_draft(draft(summary=summary), FRAME)
    assert any("talks about candidates" in p for p in problems), problems


def test_the_outlook_reason_may_name_the_rules_own_seniority_assumption():
    senior = frame_brief(
        REQUEST.model_copy(update={"seniority": "senior"}), POLICY, stats(), None, [attempt()]
    )
    reason = "{employers_30d} employers hire, and this is a {level} hire, where candidates are scarcer."
    assert check_draft(draft(outlook_reason=reason, job_title="Senior Data Analyst"), senior) == []
    assert any("talks about candidates" in p for p in check_draft(draft(outlook_reason=reason), FRAME))


def test_a_widened_search_requires_the_local_fact_and_gets_a_python_banner():
    local = stats(evidence=20, employers=18, evidence_ids=[f"p{i}" for i in range(20)])
    wide = [attempt(), attempt(days=60, n=1), attempt(where="Karnataka", scope="region", n=2)]
    frame = frame_brief(REQUEST, POLICY, stats(), local, wide)
    assert frame.banner == (
        "The search widened beyond Bangalore (to Karnataka): 20 of the 48 postings for this job are in "
        "Bangalore itself. Figures cover the wider area unless they say otherwise; the hiring outlook is "
        "judged on Bangalore alone."
    )
    assert any("include the 'local' fact" in p for p in check_draft(draft(), frame))
    assert check_draft(template_draft(frame), frame) == []  # the template always includes it


def test_the_few_postings_hedge_is_rejected_when_no_posting_says():
    none_paid = frame_brief(REQUEST, POLICY, stats(salary=None, salary_disclosed=0), None, [attempt()])
    text = "In the few postings that say, none of the {evidence} postings disclose a salary."
    zero = draft(insights=[*draft().insights[:1], InsightDraft(fact="pay", text=text), *draft().insights[2:]])
    assert any("no posting says" in p for p in check_draft(zero, none_paid))
    assert not any("no posting says" in p for p in check_draft(draft(), FRAME))  # 5 disclose: the hedge fits


def test_the_currency_note_reaches_the_prompt_and_the_header():
    from scout.prompts import brief_messages

    usd = REQUEST.model_copy(update={"currency": "USD"})
    frame = frame_brief(usd, POLICY, stats(), None, [attempt()])
    prompt = brief_messages(usd, frame)[1].content
    assert "salaries: in INR (Salaries are in INR, as the employers" in prompt
    assert "Never write another currency." in prompt  # the LLM never writes a converted figure
    result = compose(
        request=usd, frame=frame, draft=template_draft(frame), written_by="template",
        market=stats(), notes=notes(), generated_at=NOW, postings={}, audit=CLEAN,
    )  # fmt: skip
    text = to_markdown(result)
    assert "salaries in INR (band also in USD)" in text
    assert result.recommendations.salary_band_converted == frame.converted_pay
    assert result.recommendations.salary_text.endswith(
        "In USD: about USD 6,500 to USD 21,100 (median about USD 15,700), at the ECB reference rates of "
        "2026-12-11 (1 USD = 92.43 INR)."
    )
    assert result.recommendations.salary_text.startswith("INR 600,000 to INR 1,950,000 a year")


# --- Claims a run cannot make (D91) -------------------------------------------------------------
@pytest.mark.parametrize(
    "summary",
    [
        "The search widened beyond the place to capture enough data. Pay is rare.",  # the live miss
        "{evidence} postings in and around {place}. Pay is rare.",
        "Hiring spreads beyond {place} for this role. Pay is rare.",
        "We expanded the search to the wider region. Pay is rare.",
    ],
)
def test_a_claim_that_the_place_widened_is_rejected_when_it_did_not(summary):
    problems = check_draft(draft(summary=summary), FRAME)
    assert any(
        p.startswith("summary: says the search looked beyond the place, but it searched Bangalore only")
        for p in problems
    ), problems


def test_a_longer_date_window_and_other_beyonds_are_fine_and_a_widened_run_may_say_so():
    ok = (
        "The search went back {window} to find {evidence} relevant postings. Hiring reaches beyond the "
        "largest employers."
    )
    assert check_draft(draft(summary=ok), FRAME) == []
    local = stats(evidence=20, employers=18, evidence_ids=[f"p{i}" for i in range(20)])
    wide = frame_brief(REQUEST, POLICY, stats(), local, [attempt(), attempt(where="Karnataka", n=1)])
    around = "{evidence} postings in and around {place}. Pay is rare."
    assert not any("looked beyond the place" in p for p in check_draft(draft(summary=around), wide))


def test_an_offline_draft_may_not_name_adzuna_and_its_prompt_says_why():
    from scout.prompts import brief_messages

    frame = frame_brief(REQUEST, POLICY, stats(), None, [offline(attempt())])
    summary = "Adzuna lists {listed} ads for {role}. Pay is rare."
    assert any(
        p.startswith("summary: names Adzuna, but this run replayed ads saved earlier")
        for p in check_draft(draft(summary=summary), frame)
    )
    assert not any("names Adzuna" in p for p in check_draft(draft(summary=summary), FRAME))
    assert (
        "data: an offline replay of ads saved during earlier searches"
        in brief_messages(REQUEST, frame)[1].content
    )
    assert "data: an offline" not in brief_messages(REQUEST, FRAME)[1].content  # live prompts unchanged


def test_a_whole_country_is_named_once_and_an_offline_header_says_replay():
    india = REQUEST.model_copy(update={"location": "India"})
    frame = frame_brief(india, POLICY, stats(), None, [offline(attempt())])
    run = notes().model_copy(
        update={"searches": [offline(attempt())], "funnel": Funnel(fetched=10, unique=5, reposts=1)}
    )
    result = compose(
        request=india, frame=frame, draft=template_draft(frame), written_by="template",
        market=stats(), notes=run, generated_at=NOW, postings={}, audit=CLEAN,
    )  # fmt: skip
    text = to_markdown(result)
    assert text.startswith("# Talent market brief: Data Analyst in India\n")
    assert "· offline replay of saved ads · 85 postings read ·" in text
    assert "- Fetched: 10 — postings returned by the searches, before removing duplicates." in text
    assert (
        "- Unique: 4 — after removing 5 duplicates (the same ad found by more than one search) and 1 repost."
        in text
    )
    assert "**Data:** Offline replay: ads saved during earlier live searches, not Adzuna today" in text
    live = to_markdown(brief())
    assert live.startswith("# Talent market brief: Data Analyst in Bangalore, India\n")
    assert "offline replay" not in live.casefold() and "and 4 reposts." in live


def test_large_counts_have_thousands_separators_and_the_base_reason_is_a_sentence():
    wide = attempt(where="Texas", scope="region", listed=1289, fetched=150, recent=550)
    frame = frame_brief(REQUEST, POLICY, stats(), None, [wide])
    run_notes = notes().model_copy(update={"searches": [wide], "funnel": Funnel(fetched=1500, unique=1200)})
    result = compose(
        request=REQUEST, frame=frame, draft=template_draft(frame), written_by="gemini-test",
        market=stats(), notes=run_notes, generated_at=NOW, postings={}, audit=CLEAN,
    )  # fmt: skip
    text = to_markdown(result)
    assert "- **Base outlook:** Competitive. At least 42 employers (in the 150 of 1,289 ads we read)" in text
    assert ": 150 of 1,289 (550 in the last 7 days, Adzuna's count)" in text
    assert "- Fetched: 1,500 — " in text and "- Listed (a separate count): 1,289 — " in text
    assert "after removing 300 duplicates" in text
