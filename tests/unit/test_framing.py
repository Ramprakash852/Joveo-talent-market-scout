"""What Python decides before the LLM writes (facts, confidence, the outlook rule)."""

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


def attempt(where="Bangalore", scope="city", days=30, listed=66, relevant=85, n=0, fetched=None, recent=None):
    return SearchAttempt(
        attempt=n, source="fake", where=where, scope=scope, max_days_old=days, new_postings=10,
        relevant_after=relevant,
        queries=[
            QueryResult(
                title="Data Analyst",
                total_matches=listed,
                fetched=listed if fetched is None else fetched,  # all read unless a sample is asked for
                pages=[1, 2],
                recent_matches=recent,
            )
        ],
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


def test_a_partial_finding_is_lowered_whichever_way_its_basis_is_worded():
    # The basis names the population ("12 skill-covered postings of the 48 relevant"); the level
    # must not depend on how many phrases that takes (a regression: wording once decided it).
    assert confidence(12, covers=(12, 48)) == ("low", "12 postings of the 48 (partial)")
    level, why = confidence(
        3, covers=(3, 45), what=("salary-covered posting", "salary-covered postings"), pool="relevant"
    )
    assert (level, why) == ("low", "3 salary-covered postings of the 45 relevant (partial)")
    level, why = confidence(
        4, covers=(5, 45), what=("salary-covered posting", "salary-covered postings"), pool="relevant"
    )
    assert (level, why) == ("low", "4 salary-covered postings; 5 of the 45 relevant (partial)")
    assert confidence(12, covers=(30, 48))[0] == "medium"  # not partial: not lowered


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


# --- The outlook's parts (D96): base, recent activity, adjustments, final label, confidence ----
def test_a_hot_pace_moves_competitive_to_hard_to_fill_and_says_it_is_the_rule_not_a_fact():
    outlook = hiring_outlook(REQUEST, stats(share_last_7_days=0.40, employers_last_30_days=40), "Bangalore")
    assert (outlook.base, outlook.label, outlook.confidence) == ("Competitive", "Hard to fill", "medium")
    assert outlook.base_reason.startswith("40 employers posted this job in Bangalore in the 30 days")
    assert "under 10 Favourable, 10-74 Competitive and 75 or more Hard to fill" in outlook.base_reason
    assert outlook.activity.startswith("High: 40% of the relevant postings from the last 30 days appeared")
    assert "threshold is 40%" in outlook.activity
    [moved] = outlook.adjustments
    assert moved.endswith("one level harder (Competitive → Hard to fill)")
    assert "it does not show that hiring is harder" in moved


def test_normal_activity_makes_no_adjustment_and_the_base_stands():
    outlook = hiring_outlook(REQUEST, stats(employers_last_30_days=5), "Bangalore")
    assert outlook.base == outlook.label == "Favourable"
    assert outlook.activity.startswith("Normal: 34% of") and outlook.adjustments == []


def test_a_move_past_the_end_of_the_scale_says_so_instead_of_claiming_a_change():
    hot = stats(employers_last_30_days=80, share_last_7_days=0.5)
    outlook = hiring_outlook(REQUEST, hot, "Bangalore")
    assert (outlook.base, outlook.label) == ("Hard to fill", "Hard to fill")
    assert outlook.adjustments[0].endswith("but Hard to fill is already the hardest, so no change")


def test_a_dominant_employer_is_an_easier_adjustment_with_its_threshold():
    outlook = hiring_outlook(REQUEST, stats(top_employers=[count("Bulk Co", 30)]), "Bangalore")
    [moved] = outlook.adjustments
    assert moved.startswith("One employer, Bulk Co, has 62% of the postings")
    assert moved.endswith("one level easier (Competitive → Favourable)") and "threshold is 50%" in moved


def test_two_moves_are_listed_in_order_and_the_final_label_is_their_result():
    senior = REQUEST.model_copy(update={"seniority": "senior"})
    outlook = hiring_outlook(senior, stats(employers_last_30_days=5, share_last_7_days=0.5), "Bangalore")
    assert outlook.base == "Favourable" and outlook.label == "Hard to fill"
    assert [a.rsplit("(", 1)[1] for a in outlook.adjustments] == [
        "Favourable → Competitive)", "Competitive → Hard to fill)",
    ]  # fmt: skip


def test_unused_activity_says_why_and_the_basis_names_relevant_postings():
    thin = stats(postings_last_30_days=9, share_last_7_days=0.9, employers_last_30_days=9, evidence=9)
    outlook = hiring_outlook(REQUEST, thin, "Bangalore")
    assert outlook.activity == "Not used: fewer than 10 dated postings in the last 30 days"
    assert outlook.basis.startswith("9 relevant postings from 43 employers; never above medium")
    sampled = hiring_outlook(REQUEST, stats(listed_matches=200), "Bangalore")
    assert "of the ads listed for the title in the last 30 days (the source's own counts)" in sampled.activity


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
        "salary_covered": "5",  # for the summary: how strong pay and skills are (audited)
        "skill_covered": "12",
    }
    assert (demand.confidence, demand.postings, len(demand.ids)) == ("high", 48, 48)
    assert facts["pay"].values["pay_low"] == "INR 600,000" and facts["pay"].confidence == "low"
    assert facts["pay"].ids == ["s1", "s2", "s3", "s4", "s5"]
    assert facts["pay"].statement.endswith(
        "{disclosed_share} of the {evidence} relevant postings disclose pay."
    )
    assert (facts["skills"].confidence, facts["skills"].basis) == (
        "low",
        "12 skill-covered postings of the 48 relevant (partial)",
    )
    assert facts["seniority"].values["level_mix"] == "15 senior, 3 mid, 2 lead"
    assert "work_mode" not in facts  # stated in only 2 postings: a run note, not an insight


def test_no_band_and_no_skills_are_stated_honestly():
    market = stats(salary=None, salary_disclosed=2, skills_named_in=0, skills=[])
    facts = {f.id: f for f in build_facts(REQUEST, POLICY, market, None, [])}
    assert "too few for a pay band" in facts["pay"].statement and facts["pay"].values["disclosed"] == "2"
    assert facts["pay"].statement.endswith(
        "which needs at least {min_salaries} salaries."
    )  # a count, said so
    assert facts["skills"].statement.startswith("None of the {evidence} relevant postings name a skill")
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
    assert note == "directional: only 12 of the 48 relevant postings name a skill"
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


# --- Why evidence is missing, salaries, skills, currency ------------------------------------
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
        "{disclosed} of the {evidence} relevant postings disclose a salary, but only {usable}"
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
    # D96: a broad area is marked, and still counted
    assert (
        top == "SQL (5 postings, 4 employers), AI (2 postings, 1 employer; a broad area)"
    )  # D96: marked, still counted


def test_another_currency_keeps_the_employers_figures_and_converts_only_the_band():
    usd = REQUEST.model_copy(update={"currency": "USD"})
    frame = frame_brief(usd, POLICY, stats(), None, [attempt()])
    assert frame.currency_note == (
        "Salaries are in INR, as the employers in India wrote them. The salary band is also shown in USD, "
        "at the European Central Bank's euro reference rates of 2026-12-11 (1 USD = 92.43 INR); single "
        "salaries are not converted."
    )
    c = frame.converted_pay
    assert (c.currency, c.rate, c.rates_date) == ("USD", "1 USD = 92.43 INR", "2026-12-11")
    assert (round(c.low), round(c.median), round(c.high)) == (6492, 15688, 21098)  # 600k, 1.45m, 1.95m INR
    same = frame_brief(REQUEST, POLICY, stats(), None, [attempt()])
    assert same.currency_note is None and same.converted_pay is None
    no_band = frame_brief(usd, POLICY, stats(salary=None), None, [attempt()])
    assert no_band.converted_pay is None
    assert no_band.currency_note.endswith("There is no salary band to show in USD.")


# --- Sampled markets (D88) --------------------------------------------------------------------
def test_a_sampled_market_says_so_counts_employers_as_a_floor_and_takes_pace_from_adzuna():
    texas = stats(
        listed_matches=1289, recent_matches=550, share_last_7_days=550 / 1289, employers_last_30_days=57
    )
    wide = [attempt(where="Texas", scope="region", listed=1289, fetched=150, recent=550)]
    frame = frame_brief(REQUEST, POLICY, texas, None, wide)
    assert frame.sampled
    assert frame.banner.startswith(
        "Sampled: we read 150 of the 1,289 ads Adzuna lists for Data Analyst in Texas (pages 1, 2 of the "
        "newest-first list)."
    )
    assert frame.banner.endswith("the share of recent ads is Adzuna's own count.")
    assert frame.outlook.steps[0].startswith("at least 57 employers (in the 150 of 1,289 ads we read)")
    recency = next(f for f in frame.facts if f.id == "recency")
    assert recency.statement.startswith("{recent_count} of the {listed} ads Adzuna lists")
    assert (recency.values["recent_count"], recency.values["pace"], recency.ids) == ("550", "43%", [])
    assert "median_age" not in recency.values  # the sample's ages are set by the pages we chose
    assert recency.basis == "Adzuna's own counts: 550 and 1,289 ads" and recency.confidence == "high"


def test_a_sampled_brief_must_include_the_demand_fact():
    from scout.models import BriefDraft, InsightDraft
    from scout.report import check_draft

    frame = frame_brief(REQUEST, POLICY, stats(), None, [attempt(listed=1289, fetched=150)])
    draft = BriefDraft(
        summary="{evidence} postings. Pay is rare.",
        insights=[InsightDraft(fact=f, text="{evidence} postings.") for f in ("skills", "titles", "pay")],
        job_title="Data Analyst",
        outlook_reason="{employers_30d} employers hire.",
    )
    assert any("include the 'demand' fact" in p for p in check_draft(draft, frame))


def test_a_widened_run_keeps_adzunas_counts_out_of_the_mixed_area_figures():
    from scout.models import Posting, PostingReading, SearchPlan
    from scout.nodes.analyse import aggregate_market
    from scout.nodes.brief import frame_brief as frame_node

    here = [
        Posting(id=f"b{i}", title="Data Analyst", company=f"B{i}", area=["India", "Karnataka", "Bangalore"])
        for i in range(5)
    ]  # noqa: E501
    there = [
        Posting(id=f"m{i}", title="Data Analyst", company=f"M{i}", area=["India", "Karnataka", "Mysore"])
        for i in range(30)
    ]  # noqa: E501
    first = attempt(listed=900, fetched=5, recent=400)
    state = {
        "request": REQUEST, "policy": POLICY, "postings": here + there,
        "readings": [PostingReading(id=p.id, same_job=True, seniority="unknown") for p in here + there],
        "search_attempts": [first, attempt(where="Karnataka", scope="region", n=1)],
        "search_plan": SearchPlan(
            queries=[], where="Karnataka", scope="region", max_days_old=30, target_postings=150
        ),
    }  # fmt: skip
    state |= aggregate_market(state)
    assert state["market"].listed_matches is None  # Bangalore's counts do not describe Karnataka
    frame = frame_node(state)["brief_frame"]
    assert (
        frame.outlook.values["recent_pace"] == "44%"
    )  # the outlook is judged on Bangalore: its counts apply


# --- Offline replays (D91) ---------------------------------------------------------------------
def offline(a: SearchAttempt) -> SearchAttempt:
    return a.model_copy(update={"source": "offline recordings (2026-12-13)"})


def test_an_offline_replay_says_so_and_never_calls_the_saved_counts_adzunas():
    frame = frame_brief(REQUEST, POLICY, stats(), None, [offline(attempt())])
    assert frame.offline
    assert frame.banner.startswith(
        "Offline replay: every figure comes from ads saved during earlier live searches (the newest saved "
        "on 2026-12-13), not from Adzuna today, so counts describe the saved ads, not the market."
    )
    demand = next(f for f in frame.facts if f.id == "demand")
    assert " Separately, {listed} saved ads have {role} in the title in {place}" in demand.statement
    live = frame_brief(REQUEST, POLICY, stats(), None, [attempt()])
    assert not live.offline and live.banner is None
    assert next(f for f in live.facts if f.id == "demand").statement.endswith(
        " Separately, Adzuna lists {listed} ads with {role} in the title in {place} for the last {window}, "
        "counted before duplicates are removed or any ad is read."
    )


def test_an_offline_replay_that_finds_nothing_says_it_proves_nothing_about_the_market():
    frame = frame_brief(REQUEST, POLICY, MarketStats(), None, [offline(attempt(listed=0, relevant=0))])
    assert frame.banner.startswith("No saved ads match this job after 1 search")
    assert frame.banner.endswith("so this says nothing about the market: run it live.")


def test_an_offline_sample_is_a_sample_of_the_saved_ads():
    texas = stats(listed_matches=161, recent_matches=70, share_last_7_days=70 / 161)
    wide = [offline(attempt(where="Texas", scope="region", listed=161, fetched=150, recent=70))]
    frame = frame_brief(REQUEST, POLICY, texas, None, wide)
    assert "Sampled: we read 150 of the 161 saved ads for Data Analyst in Texas" in frame.banner
    assert frame.banner.endswith("the share of recent ads is counted in the saved ads.")
    recency = next(f for f in frame.facts if f.id == "recency")
    assert "{listed} saved ads for the last" in recency.statement and "Adzuna" not in recency.statement
    assert recency.basis == "counts of the saved ads: 70 and 161 ads"
