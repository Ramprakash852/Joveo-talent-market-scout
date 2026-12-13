"""Phase 11: what Python decides before the LLM writes (facts, confidence, the outlook rule)."""

from __future__ import annotations

import pytest

from scout.analysis.framing import (
    build_facts,
    confidence,
    frame_brief,
    hiring_outlook,
    is_local,
    lead_skills,
    place_widened,
    title_options,
)
from scout.models import (
    Count,
    HiringRequest,
    MarketStats,
    Posting,
    QueryResult,
    RunPolicy,
    SalaryBand,
    SearchAttempt,
)

POLICY = RunPolicy()
REQUEST = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")


def count(name, n, total=48):
    return Count(name=name, postings=n, share=n / total, ids=[f"{name}-{i}" for i in range(n)])


def stats(**changes) -> MarketStats:
    """The live Bangalore run's numbers (D64-D67), with changes."""
    base = dict(
        distinct=85, read=85, same_job=48, evidence=48, evidence_ids=[f"p{i}" for i in range(48)],
        titles=[
            count("Data Analyst", 14), count("Senior Data Analyst", 9), count("Data Management Analyst", 3)
        ],
        skills=[count("SQL", 5), count("Business Intelligence", 3), count("Python", 1)],
        skills_named_in=12, salary_disclosed=5, employers=43,
        top_employers=[count("Eurofins", 3), count("Euromonitor", 2)],
        median_age_days=9.9, postings_last_30_days=48, employers_last_30_days=42, share_last_7_days=0.34,
        seniority_mix={"unknown": 28, "senior": 15, "mid": 3, "lead": 2},
        work_mode_mix={"unknown": 46, "onsite": 2},
        salary=SalaryBand(
            currency="INR", disclosed=5, excluded=0, low=600_000, median=1_450_000, high=1_950_000,
            basis="min-max", confidence="low", ids=["s1", "s2", "s3", "s4", "s5"],
        ),
    )  # fmt: skip
    return MarketStats(**(base | changes))


def attempt(where="Bangalore", scope="city", days=30, listed=66, relevant=85, n=0):
    return SearchAttempt(
        attempt=n, source="fake", where=where, scope=scope, max_days_old=days, new_postings=10,
        relevant_after=relevant,
        queries=[QueryResult(title="Data Analyst", total_matches=listed, fetched=50)],
    )  # fmt: skip


# --- Confidence: one rule for every finding --------------------------------------------------
@pytest.mark.parametrize(
    ("n", "level"), [(0, "low"), (9, "low"), (10, "medium"), (29, "medium"), (30, "high")]
)
def test_confidence_follows_the_number_of_postings(n, level):
    assert confidence(n)[0] == level


@pytest.mark.parametrize(
    "rule",
    [{"covers": (12, 48)}, {"widened": True}, {"unread_share": 0.2}],
)
def test_partial_coverage_a_wider_area_or_unread_postings_lower_it_one_level(rule):
    level, why = confidence(40, **rule)
    assert level == "medium" and why.startswith("40 postings; ")


def test_several_reasons_still_lower_it_only_once_and_never_below_low():
    assert confidence(40, covers=(40, 100), widened=True, unread_share=0.5)[0] == "medium"
    assert confidence(5, widened=True)[0] == "low"
    assert confidence(30, covers=(30, 60))[0] == "high"  # exactly half is not partial


# --- The hiring outlook ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("employers", "label"),
    [(0, "Favourable"), (9, "Favourable"), (10, "Competitive"), (74, "Competitive"), (75, "Hard to fill")],
)
def test_employers_hiring_in_the_last_30_days_set_the_level(employers, label):
    outlook = hiring_outlook(REQUEST, stats(employers_last_30_days=employers), "Bangalore")
    assert outlook.label == label
    assert outlook.values["employers_30d"] == str(employers)


def test_bangalore_is_competitive_with_medium_confidence():
    outlook = hiring_outlook(REQUEST, stats(), "Bangalore")
    assert (outlook.label, outlook.confidence) == ("Competitive", "medium")  # capped: no supply data
    assert (
        outlook.steps[-1]
        == "pace: 34% in the last 7 days (steady hiring gives about 23%), under 40%: no change"
    )
    assert outlook.values["steady"] == "23%"  # the LLM sees the baseline, so it cannot call 34% "steady"


def test_one_dominant_employer_makes_it_one_step_easier():
    outlook = hiring_outlook(REQUEST, stats(top_employers=[count("Bulk Co", 30)]), "Bangalore")
    assert outlook.label == "Favourable"
    assert outlook.values["top_employer"] == "Bulk Co" and "{top_employer}" in outlook.reason


def test_a_senior_request_and_a_hot_pace_each_make_it_one_step_harder():
    senior = REQUEST.model_copy(update={"seniority": "senior"})
    assert hiring_outlook(senior, stats(), "Bangalore").label == "Hard to fill"
    assert hiring_outlook(REQUEST, stats(share_last_7_days=0.40), "Bangalore").label == "Hard to fill"
    few = stats(employers_last_30_days=5, share_last_7_days=0.5)
    assert hiring_outlook(senior, few, "Bangalore").label == "Hard to fill"  # two steps from Favourable
    assert (
        hiring_outlook(senior, stats(employers_last_30_days=80), "Bangalore").label == "Hard to fill"
    )  # capped


def test_pace_from_fewer_than_10_dated_postings_is_ignored():
    thin = stats(postings_last_30_days=9, share_last_7_days=0.9, employers_last_30_days=9, evidence=9)
    outlook = hiring_outlook(REQUEST, thin, "Bangalore")
    assert outlook.label == "Favourable" and "recent_pace" not in outlook.values
    assert outlook.confidence == "low"


def test_no_postings_gives_a_default_label_that_says_so():
    outlook = hiring_outlook(REQUEST, MarketStats(), "Bangalore")
    assert (outlook.label, outlook.confidence) == ("Favourable", "low")
    assert any("a default, not evidence" in step for step in outlook.steps)


# --- Facts -----------------------------------------------------------------------------------
def test_bangalore_facts_carry_python_numbers_confidence_and_ids():
    facts = {f.id: f for f in build_facts(REQUEST, POLICY, stats(), None, [attempt()])}
    assert list(facts) == ["demand", "employers", "recency", "pay", "skills", "seniority", "titles"]
    demand = facts["demand"]
    assert demand.values == {
        "evidence": "48",
        "read": "85",
        "employers": "43",
        "listed": "66",
        "window": "30 days",
    }
    assert (demand.confidence, demand.postings, len(demand.ids)) == ("high", 48, 48)
    assert facts["pay"].values["pay_low"] == "INR 600,000" and facts["pay"].confidence == "low"
    assert facts["pay"].ids == ["s1", "s2", "s3", "s4", "s5"]
    assert (facts["skills"].confidence, facts["skills"].basis) == (
        "low",
        "12 postings; covers 12 of 48 (partial)",
    )
    assert facts["seniority"].values["level_mix"] == "15 senior, 3 mid, 2 lead"
    assert "work_mode" not in facts  # stated in only 2 postings: a run note, not an insight


def test_no_band_and_no_skills_are_stated_honestly():
    market = stats(salary=None, salary_disclosed=2, skills_named_in=0, skills=[])
    facts = {f.id: f for f in build_facts(REQUEST, POLICY, market, None, [])}
    assert "too few for a pay band" in facts["pay"].statement and facts["pay"].values["disclosed"] == "2"
    assert facts["skills"].statement.startswith("None of the {evidence} postings name a skill")
    assert "listed" not in facts["demand"].values  # no search recorded: no Adzuna total to quote


def test_a_widened_place_adds_the_local_figures_and_lowers_wider_findings():
    local = stats(evidence=20, employers=18, evidence_ids=[f"p{i}" for i in range(20)])
    facts = {f.id: f for f in build_facts(REQUEST, POLICY, stats(), local, [attempt()])}
    assert facts["local"].values["local_evidence"] == "20" and facts["local"].confidence == "medium"
    assert facts["demand"].confidence == "medium"  # 48 postings, but from a wider area
    assert "includes postings from a wider area" in facts["demand"].basis


def test_nothing_found_means_no_facts():
    assert build_facts(REQUEST, POLICY, MarketStats(), None, [attempt(listed=0)]) == []


# --- Recommendations -------------------------------------------------------------------------
def test_title_options_are_the_requested_role_then_titles_used_twice():
    assert title_options(REQUEST, stats()) == [
        "Data Analyst",
        "Senior Data Analyst",
        "Data Management Analyst",
    ]
    senior = REQUEST.model_copy(update={"seniority": "senior"})
    assert title_options(senior, stats()) == [
        "Senior Data Analyst",
        "Data Analyst",
        "Data Management Analyst",
    ]


def test_lead_skills_are_named_twice_or_more_and_say_how_far_to_trust_them():
    skills, note = lead_skills(stats())
    assert [s.name for s in skills] == ["SQL", "Business Intelligence"]  # Python named once: left out
    assert note == "directional: only 12 of 48 postings name a skill"
    assert lead_skills(stats(skills_named_in=0, skills=[]))[0] == []


# --- The frame -------------------------------------------------------------------------------
def test_thin_and_empty_evidence_get_python_banners():
    thin = frame_brief(REQUEST, POLICY, stats(evidence=12), None, [attempt(relevant=14)])
    assert thin.evidence_status == "thin"
    assert thin.banner.startswith("Insufficient evidence: only 12 postings are this job")
    assert "Bangalore (city), last 30 days: 14 matching titles" in thin.banner
    empty = frame_brief(REQUEST, POLICY, MarketStats(), None, [attempt(), attempt(days=60, n=1)])
    assert empty.evidence_status == "none" and "after 2 searches" in empty.banner
    assert frame_brief(REQUEST, POLICY, stats(), None, [attempt()]).banner is None


def test_one_placeholder_never_has_two_values():
    frame = frame_brief(REQUEST, POLICY, stats(), None, [attempt()])
    assert frame.general == {
        "role": "Data Analyst",
        "place": "Bangalore",
        "country": "India",
        "outlook": "Competitive",
    }


# --- Where the evidence comes from -----------------------------------------------------------
def test_place_widened_only_when_a_later_search_looked_elsewhere():
    assert not place_widened([attempt(), attempt(days=60, n=1)])  # a longer window, same place
    assert not place_widened([attempt(), attempt(where="Bangalore, Karnataka", n=1)])
    assert place_widened([attempt(), attempt(where="Karnataka", scope="region", n=1)])


def test_a_posting_is_local_when_its_area_or_location_names_the_place():
    places = {"bangalore"}
    assert is_local(Posting(id="a", title="x", area=["India", "Karnataka", "Bangalore"]), places)
    assert is_local(Posting(id="b", title="x", location="Bangalore, Karnataka"), places)
    assert not is_local(Posting(id="c", title="x", area=["India", "Karnataka", "Mysore"]), places)
    assert is_local(Posting(id="d", title="x", area=["US", "Texas", "Austin"]), {"texas"})


# --- Phase 13: why evidence is missing, salaries, skills, currency ---------------------------
def test_a_failed_search_is_never_reported_as_an_empty_market():
    failed = frame_brief(
        REQUEST, POLICY, MarketStats(), None, [attempt(listed=0)], "'Data Analyst': quota used"
    )
    assert failed.banner.startswith(
        "The job search failed before finding any postings: 'Data Analyst': quota"
    )
    assert "that does not mean there are no such jobs" in failed.banner
    partial = frame_brief(REQUEST, POLICY, stats(), None, [attempt()], "Adzuna did not answer twice")
    assert partial.banner.startswith("The job search stopped early: Adzuna did not answer twice.")


def test_offline_mode_without_recordings_says_so():
    empty = attempt(listed=0).model_copy(update={"source": "offline recordings (none found)"})
    frame = frame_brief(REQUEST, POLICY, MarketStats(), None, [empty])
    assert frame.banner.startswith("Offline mode has no recorded postings to search")


def test_many_unread_postings_are_in_the_banner():
    frame = frame_brief(REQUEST, POLICY, stats(not_read=17, distinct=85), None, [attempt()])
    assert "17 of the 85 postings could not be read by the LLM" in frame.banner
    assert frame_brief(REQUEST, POLICY, stats(not_read=16, distinct=85), None, [attempt()]).banner is None


def test_left_out_salaries_are_named_in_the_pay_finding():
    market = stats(salary_not_annual_ids=["a", "b"], salary_typo_ids=["c"])
    pay = next(f for f in build_facts(REQUEST, POLICY, market, None, [attempt()]) if f.id == "pay")
    assert "{pay_not_annual} left out as probably hourly or monthly" in pay.statement
    assert (pay.values["pay_not_annual"], pay.values["pay_typos"]) == ("2", "1")
    no_band = stats(salary=None, salary_disclosed=4, salary_not_annual_ids=["a", "b"])
    pay = next(f for f in build_facts(REQUEST, POLICY, no_band, None, []) if f.id == "pay")
    assert pay.statement.startswith(
        "{disclosed} of the {evidence} postings disclose a salary, but only {usable}"
    )
    assert pay.values["usable"] == "2"


def test_lead_skills_need_two_employers_and_say_what_was_left_out():
    market = stats(
        skills=[
            count("SQL", 5).model_copy(update={"employers": 4}),
            count("AI", 2).model_copy(update={"employers": 1}),
        ]
    )
    skills, note = lead_skills(market)
    assert [s.name for s in skills] == ["SQL"]
    assert note.endswith("; left out, named by one employer only: AI")
    top = next(f for f in build_facts(REQUEST, POLICY, market, None, []) if f.id == "skills").values[
        "top_skills"
    ]
    assert top == "SQL (5 postings, 4 employers), AI (2 postings, 1 employer)"


def test_another_requested_currency_is_named_not_converted():
    usd = REQUEST.model_copy(update={"currency": "USD"})
    frame = frame_brief(usd, POLICY, stats(), None, [attempt()])
    assert frame.currency_note == (
        "You asked for USD; salaries are shown in INR, as the employers in India wrote them. "
        "This agent does not convert currencies."
    )
    assert frame_brief(REQUEST, POLICY, stats(), None, [attempt()]).currency_note is None
