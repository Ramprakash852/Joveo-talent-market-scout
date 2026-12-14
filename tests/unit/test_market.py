"""Phase 9: the market numbers, computed in Python from postings and the LLM's readings."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from scout.analysis.market import (
    fits_level,
    grounded_skills,
    is_broad_area,
    is_grounded,
    market_stats,
    salary_band,
    screen_salaries,
    skill_key,
)
from scout.models import HiringRequest, Posting, PostingReading, RunPolicy

POLICY = RunPolicy(min_disclosed_salaries=3)
REQUEST = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
NOW = datetime(2026, 12, 12, tzinfo=UTC)


def posting(i, title="Data Analyst", text="", **extra):
    return Posting(
        id=f"p{i}", title=title, company=extra.pop("company", f"Co {i}"), description=text, **extra
    )


def reading(i, same_job=True, seniority="unknown", skills=(), work_mode="unknown"):
    return PostingReading(
        id=f"p{i}", same_job=same_job, seniority=seniority, skills=list(skills), work_mode=work_mode
    )


# --- Skills are counted only when written in the posting -------------------------------------
@pytest.mark.parametrize(
    ("skill", "text", "grounded"),
    [
        ("Power BI", "Dashboards in PowerBI and SQL", True),  # spacing does not matter
        ("SQL", "Strong sql skills", True),
        ("Excel", "Advanced MS Excel", True),
        ("Microsoft Excel", "Advanced Excel", True),  # an alias of a word in the text
        ("Tableau", "Dashboards in Power BI", False),  # a typical skill the ad does not name
        ("R", "Experience with R and Python", True),
        ("R", "Strong reporting and research", False),  # a short name must be a whole word
        ("C++", "Modern C++ and Rust", True),
        ("C", "Modern C++ and Rust", False),
        ("Go", "Go and Kubernetes", True),
        ("Go", "Good communication", False),
        ("BI", "Reporting and BI tools", True),  # a short name with a long alias
        ("BI", "Business intelligence dashboards", True),
        ("BI", "Bilingual analyst", False),
        ("Business Intelligence", "BI dashboards", True),
    ],
)
def test_a_skill_counts_only_when_the_posting_names_it(skill, text, grounded):
    assert is_grounded(skill, posting(1, text=text)) is grounded


def test_grounding_reports_what_it_drops():
    kept, dropped = grounded_skills(
        reading(1, skills=["SQL", "Tableau", "Python"]), posting(1, text="SQL and Python")
    )
    assert (kept, dropped) == (["SQL", "Python"], 1)


# --- The whole skill path: reading -> validation -> grounding -> normalisation -> counting --------
def skills_of(texts_and_skills):
    """market_stats over one evidence posting per (text, skills the LLM read)."""
    postings_ = [posting(i, text=text) for i, (text, _) in enumerate(texts_and_skills)]
    readings = [reading(i, skills=skills) for i, (_, skills) in enumerate(texts_and_skills)]
    return market_stats(REQUEST, POLICY, postings_, readings, [], ["Data Analyst"])


def test_several_skills_in_one_posting_each_count_once_and_coverage_counts_postings():
    stats = skills_of([
        ("SQL, Python and Power BI dashboards", ["SQL", "Python", "Power BI"]),
        ("We use SQL. More SQL. SQL every day.", ["SQL", "sql", "SQL"]),  # repeated mentions: one
        ("About us: a leading company in Bangalore.", []),  # an employer introduction: no skill
    ])  # fmt: skip
    assert [(c.name, c.postings) for c in stats.skills] == [("SQL", 2), ("Power BI", 1), ("Python", 1)]
    assert (stats.evidence, stats.skills_named_in, stats.skills_dropped) == (3, 2, 0)


def test_a_skill_the_text_does_not_name_is_never_counted():
    stats = skills_of([("Build reports in Excel", ["Excel", "Tableau", "SQL"])])  # typical, not written
    assert [c.name for c in stats.skills] == ["Excel"] and stats.skills_dropped == 2
    nothing_written = skills_of([("Join our analytics team", ["Python"])])
    assert nothing_written.skills == [] and nothing_written.skills_named_in == 0


def test_spelling_variants_are_one_skill_and_no_new_skill_is_made():
    stats = skills_of([
        ("Postgres and ReactJS", ["Postgres", "ReactJS"]),
        ("PostgreSQL with React.js", ["PostgreSQL", "React.js"]),
        ("React front end, JavaScript", ["React", "JavaScript"]),
        ("JS and PostgreSQL", ["JS", "PostgreSQL"]),
    ])  # fmt: skip
    counted = {skill_key(c.name): c.postings for c in stats.skills}
    assert counted == {"postgresql": 3, "react": 3, "javascript": 2}


def test_malformed_skill_values_are_cleaned_or_rejected_never_silently_emptied():
    cleaned = PostingReading(
        id="p1", same_job=True, seniority="unknown", skills=["  SQL ", "", "x" * 41, *map(str, range(9))]
    )
    assert cleaned.skills[:1] == ["SQL"] and len(cleaned.skills) == 8  # blank and over-long dropped, 8 kept
    with pytest.raises(ValidationError):
        PostingReading(
            id="p1", same_job=True, seniority="unknown", skills="SQL, Python"
        )  # not a list: the batch is re-asked
    with pytest.raises(ValidationError):
        PostingReading(id="p1", same_job=True, seniority="unknown", skills=None)


def test_data_analytics_and_analytics_are_one_broad_area_counted_once_per_posting():
    assert skill_key("Data Analytics") == skill_key("analytics") == skill_key("data-analytics")
    stats = skills_of([
        ("Data analytics and SQL; analytics daily.", ["Data Analytics", "analytics", "SQL"]),
        ("Analytics for the sales team.", ["analytics"]),
    ])  # fmt: skip
    assert [(c.postings, is_broad_area(c.name)) for c in stats.skills] == [(2, True), (1, False)]


def test_broad_areas_are_told_apart_from_concrete_skills():
    assert all(is_broad_area(s) for s in ("Data Analytics", "analytics", "BI", "Business Intelligence", "AI"))
    assert not any(is_broad_area(s) for s in ("SQL", "Python", "Power BI", "DAX", "Excel", "Tableau"))


def test_skill_spellings_share_one_key():
    assert skill_key("Power BI") == skill_key("powerbi") == skill_key("Microsoft Power BI")
    assert skill_key("MS Excel") == skill_key("Excel")
    assert skill_key("BI") == skill_key("Business Intelligence")  # measured as two separate counts


# --- Levels -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("requested", "read", "fits"),
    [
        ("any", "senior", True),
        ("senior", "senior", True),
        ("senior", "unknown", True),
        ("senior", "entry", False),
        ("entry", "mid", False),
        ("lead", "lead", True),
    ],
)
def test_a_level_fits_the_request(requested, read, fits):
    assert fits_level(requested, read) is fits


# --- Salary band: employer-disclosed only -------------------------------------------------------
def paid(i, low, high=None, predicted=False):
    return posting(i, salary_min=low, salary_max=high, salary_is_predicted=predicted)


def test_no_band_below_three_disclosed_salaries():
    assert salary_band([paid(1, 600_000), paid(2, 900_000)], "INR", POLICY) is None


def test_three_to_nine_give_the_median_with_the_lowest_and_highest():
    band = salary_band(
        [paid(1, 600_000), paid(2, 700_000, 1_500_000), paid(3, 1_900_000, 2_000_000)], "INR", POLICY
    )
    assert (band.low, band.median, band.high, band.basis, band.confidence) == (
        600_000, 1_100_000, 1_950_000, "min-max", "low"
    )  # fmt: skip
    assert (band.currency, band.disclosed, band.ids) == ("INR", 3, ["p1", "p2", "p3"])


def test_ten_or_more_give_the_middle_half():
    band = salary_band([paid(i, 1_000_000 + 100_000 * i) for i in range(12)], "INR", POLICY)
    assert band.basis == "p25-p75" and band.confidence == "medium" and band.excluded == 0
    assert (band.low, band.median, band.high) == (1_275_000, 1_550_000, 1_825_000)


def test_estimates_are_never_used_and_a_lone_bound_is_its_own_midpoint():
    postings = [
        paid(1, 600_000),
        paid(2, None, 800_000),
        paid(3, 1_000_000),
        paid(4, 9_000_000, predicted=True),
    ]
    band = salary_band(postings, "INR", POLICY)
    assert band.ids == ["p1", "p2", "p3"] and band.high == 1_000_000


def test_a_figure_that_looks_monthly_is_left_out_and_counted():
    band = salary_band(
        [paid(1, 1_200_000), paid(2, 1_500_000), paid(3, 1_800_000), paid(4, 60_000)], "INR", POLICY
    )
    assert band.ids == ["p1", "p2", "p3"] and band.excluded == 1


# --- The whole picture --------------------------------------------------------------------------
def test_market_stats_counts_only_the_evidence_set():
    request = REQUEST.model_copy(update={"seniority": "senior"})
    postings_ = [
        posting(1, "Senior Data Analyst", "SQL and Python", matched_query="Data Analyst", created=NOW),
        posting(
            2, "Sr. Data Analyst", "Power BI", matched_query="Data Analyst", created=NOW - timedelta(days=3)
        ),
        posting(3, "Data Analyst", "SQL", matched_query="Data Analyst", created=NOW - timedelta(days=10)),
        posting(
            4, "Junior Data Analyst", "Excel", matched_query="Data Analyst", created=NOW
        ),  # another level
        posting(5, "Reporting Analyst", "Accounts payable", matched_query="Reporting Analyst"),  # another job
        posting(6, "Data Analyst", "unread", matched_query="Data Analyst"),  # its batch failed
        posting(7, "Data Analyst", "SQL", repost_of="p3"),  # a repost: never counted
    ]
    readings = [
        reading(1, seniority="senior", skills=["SQL", "Python", "Tableau"], work_mode="hybrid"),
        reading(2, seniority="senior", skills=["Power BI"]),
        reading(3, skills=["sql"]),
        reading(4, seniority="entry", skills=["Excel"]),
        reading(5, same_job=False),
    ]
    stats = market_stats(request, POLICY, postings_, readings, ["p6"], ["Data Analyst", "Reporting Analyst"])
    assert (stats.distinct, stats.read, stats.not_read, stats.same_job, stats.evidence) == (6, 5, 1, 4, 3)
    assert stats.evidence_ids == ["p1", "p2", "p3"]
    assert [(t.title, t.found, t.same_job) for t in stats.by_title] == [
        ("Data Analyst", 5, 4), ("Reporting Analyst", 1, 0)
    ]  # fmt: skip
    assert [(s.name, s.postings) for s in stats.skills] == [("SQL", 2), ("Power BI", 1), ("Python", 1)]
    assert stats.skills[0].ids == ["p1", "p3"] and round(stats.skills[0].share, 2) == 0.67
    assert (stats.skills_named_in, stats.skills_dropped) == (3, 1)  # Tableau is not in the text
    assert [(t.name, t.postings) for t in stats.titles][0] == ("Senior Data Analyst", 2)  # Sr. = Senior
    assert stats.seniority_mix == {"senior": 2, "unknown": 1, "entry": 1}
    assert stats.work_mode_mix == {"hybrid": 1, "unknown": 2}
    assert (stats.employers, stats.top_employer.postings) == (3, 1)
    assert (stats.newest_posting, stats.median_age_days, stats.share_last_7_days) == (NOW, 3.0, 2 / 3)


def test_nothing_read_gives_empty_numbers_not_errors():
    stats = market_stats(REQUEST, POLICY, [posting(1)], [], ["p1"], ["Data Analyst"])
    assert (stats.read, stats.not_read, stats.evidence, stats.salary, stats.median_age_days) == (
        0,
        1,
        0,
        None,
        None,
    )
    assert stats.skills == [] and stats.top_employer is None


def test_pace_and_the_outlooks_employer_count_look_at_the_last_30_days_only():
    """A 60-day window must not dilute pace (D73): older postings count in ages, not in pace."""
    ages = [0, 2, 5, 10, 20, 29, 40, 50, 59]  # days before the newest posting
    postings_ = [
        posting(i, created=NOW - timedelta(days=age), company="Big Co" if i < 3 else f"Co {i}")
        for i, age in enumerate(ages)
    ]
    postings_.append(posting(99, company="Undated Co"))  # no date: cannot be shown to be old
    readings = [reading(p.id[1:]) for p in postings_]
    stats = market_stats(REQUEST, POLICY, postings_, readings, [], ["Data Analyst"])
    assert stats.median_age_days == 20.0  # every dated posting, 60 days included
    assert (stats.postings_last_30_days, stats.employers_last_30_days) == (7, 5)  # 6 dated + undated
    assert stats.share_last_7_days == 3 / 6  # of the 6 DATED postings from the last 30 days
    assert [(c.name, c.postings) for c in stats.top_employers][:2] == [("Big Co", 3), ("Co 3", 1)]
    assert stats.top_employer == stats.top_employers[0]


# --- Salary screening (D83) ------------------------------------------------------------------
def pay(i, low, high=None):
    return Posting(
        id=f"s{i}", title="Data Analyst", salary_min=low, salary_max=high or low, salary_is_predicted=False
    )


def test_hourly_or_monthly_figures_under_the_annual_floor_are_left_out_and_counted():
    usd = [pay(1, 25), pay(2, 30), pay(3, 80_000), pay(4, 90_000), pay(5, 100_000)]
    band = salary_band(usd, "USD", POLICY)
    assert (band.low, band.high, band.disclosed) == (80_000, 100_000, 3)
    assert (band.excluded, band.excluded_not_annual, band.excluded_high) == (2, 2, 0)
    inr_monthly = [pay(1, 50_000), pay(2, 1_200_000), pay(3, 1_400_000), pay(4, 1_500_000)]
    assert salary_band(inr_monthly, "INR", POLICY).excluded_not_annual == 1  # 50,000 a month


def test_mixed_periods_never_make_a_band_out_of_hourly_figures():
    """Before D83, [25, 30, 80,000] gave a band of 25 - 80,000 (the median was 30)."""
    assert salary_band([pay(1, 25), pay(2, 30), pay(3, 80_000)], "USD", POLICY) is None
    kept, not_annual, typos = screen_salaries([pay(1, 25), pay(2, 30), pay(3, 80_000)], "USD")
    assert (list(kept), not_annual, typos) == (["s3"], ["s1", "s2"], [])


def test_a_figure_over_four_times_the_median_is_left_out_as_a_typo():
    inr = [pay(1, 800_000), pay(2, 900_000), pay(3, 1_000_000), pay(4, 9_000_000)]
    band = salary_band(inr, "INR", POLICY)
    assert (band.high, band.excluded_high, band.ids) == (1_000_000, 1, ["s1", "s2", "s3"])


def test_screened_salaries_are_recorded_in_the_stats():
    postings_ = [
        posting(i, salary_min=v, salary_max=v, salary_is_predicted=False)
        for i, v in enumerate([20, 700_000, 800_000, 900_000, 9_000_000])
    ]  # noqa: E501
    readings = [reading(i) for i in range(5)]
    stats = market_stats(REQUEST, POLICY, postings_, readings, [], ["Data Analyst"])
    assert (stats.salary_not_annual_ids, stats.salary_typo_ids) == (["p0"], ["p4"])
    assert stats.salary.ids == ["p1", "p2", "p3"]


def test_skills_record_how_many_employers_name_them():
    postings_ = [
        posting(1, text="AI and SQL", company="Eurofins"),
        posting(2, text="AI and SQL", company="Eurofins"),  # the same boilerplate, another job
        posting(3, text="SQL", company="Other"),
    ]
    readings = [reading(i, skills=["AI", "SQL"]) for i in (1, 2)] + [reading(3, skills=["SQL"])]
    stats = market_stats(REQUEST, POLICY, postings_, readings, [], ["Data Analyst"])
    assert [(s.name, s.postings, s.employers) for s in stats.skills] == [("SQL", 3, 2), ("AI", 2, 1)]


def test_adzuna_counts_replace_the_samples_pace():
    postings_ = [posting(i, created=NOW - timedelta(days=i)) for i in range(20)]
    readings = [reading(i) for i in range(20)]
    sample = market_stats(REQUEST, POLICY, postings_, readings, [], ["Data Analyst"], window_days=30)
    counted = market_stats(
        REQUEST, POLICY, postings_, readings, [], ["Data Analyst"], window_days=30, adzuna_counts=(550, 1289)
    )
    assert sample.share_last_7_days == 8 / 20 and sample.listed_matches is None
    assert (counted.share_last_7_days, counted.recent_matches, counted.listed_matches) == (
        550 / 1289,
        550,
        1289,
    )
