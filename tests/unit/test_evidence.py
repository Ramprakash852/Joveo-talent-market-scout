"""Phase 12: the evidence trail. The appendix, the citations and an audit that recomputes every figure."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from scout.analysis.framing import frame_brief
from scout.analysis.market import market_stats
from scout.evidence import appendix, audit, safe_link, why_left_out
from scout.models import (
    HiringRequest,
    Insight,
    Posting,
    PostingReading,
    QueryResult,
    RunPolicy,
    SearchAttempt,
)
from scout.report import citation

POLICY = RunPolicy()
REQUEST = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
NOW = datetime(2026, 12, 13, tzinfo=UTC)
AREA = ["India", "Karnataka", "Bangalore"]


def market_data(n: int = 40):
    """A realistic run: dates, employers (one with 3 ads), titles, disclosed salaries, skills, levels."""
    postings, readings = [], []
    for i in range(n):
        disclosed = i % 4 == 0
        postings.append(
            Posting(
                id=f"p{i:03d}",
                title="Senior Data Analyst" if i % 3 == 0 else "Data Analyst",
                company="Acme" if i < 3 else f"Co {i}",
                area=AREA,
                location="Bangalore, Karnataka",
                created=NOW - timedelta(days=i * 0.9),
                description="SQL and Power BI dashboards" if i % 2 else "Python reporting",
                salary_min=1_000_000 + 20_000 * i if disclosed else None,
                salary_max=1_400_000 + 20_000 * i if disclosed else None,
                salary_is_predicted=not disclosed,
                url=f"https://www.adzuna.in/details/{i}",
            )
        )
        readings.append(
            PostingReading(
                id=f"p{i:03d}",
                same_job=i % 10 != 9,  # every tenth is another job
                seniority="senior" if i % 3 == 0 else "unknown",
                skills=["SQL", "Power BI", "Tableau"] if i % 2 else ["Python"],  # Tableau is never written
                work_mode="hybrid" if i % 5 == 0 else "unknown",
            )
        )
    postings.append(Posting(id="r1", title="Data Analyst", company="Co 1", repost_of="p001"))
    return postings, readings


ATTEMPTS = [
    SearchAttempt(
        attempt=0, source="fake", where="Bangalore", scope="city", max_days_old=30, new_postings=40,
        relevant_after=40, queries=[QueryResult(title="Data Analyst", total_matches=52, fetched=40)],
    )
]  # fmt: skip


def framed(postings, readings, window=30):
    market = market_stats(REQUEST, POLICY, postings, readings, [], ["Data Analyst"], window_days=window)
    return market, frame_brief(REQUEST, POLICY, market, None, ATTEMPTS)


# --- The audit -------------------------------------------------------------------------------
def test_the_audit_recomputes_every_figure_and_finds_them_all_matching():
    postings, readings = market_data()
    market, frame = framed(postings, readings)
    result = audit(REQUEST, POLICY, frame, market, postings, readings, ATTEMPTS, 30)
    assert result.problems == []
    assert result.checked > 60
    assert market.salary is not None and market.skills and market.top_employers[0].name == "Acme"


def tamper(field, change):
    def apply(market, frame):
        if field == "fact":
            return market, frame.model_copy(update=change(frame))
        return market.model_copy(update={field: change(market)}), frame

    return apply


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (tamper("evidence", lambda m: m.evidence + 1), "evidence count"),
        (tamper("evidence_ids", lambda m: m.evidence_ids[1:]), "evidence postings"),
        (tamper("employers", lambda m: m.employers - 1), "employers:"),
        (
            tamper("skills", lambda m: [m.skills[0].model_copy(update={"ids": m.skills[0].ids[1:]})]),
            "skill 'Python'",  # the most named skill
        ),
        (tamper("titles", lambda m: [m.titles[0].model_copy(update={"postings": 99})]), "title '"),
        (
            tamper(
                "top_employers",
                lambda m: [m.top_employers[0].model_copy(update={"ids": ["p010", "p011", "p012"]})],
            ),
            "employer 'Acme'",
        ),
        (
            tamper("salary", lambda m: m.salary.model_copy(update={"low": m.salary.low + 50_000})),
            "pay band: low",
        ),
        (
            tamper("salary", lambda m: m.salary.model_copy(update={"ids": m.salary.ids[1:]})),
            "pay band: its salaries",
        ),
        (tamper("salary_disclosed_ids", lambda m: m.salary_disclosed_ids[:-1]), "disclosed salaries"),
        (
            tamper("level_ids", lambda m: {**m.level_ids, "senior": m.level_ids["senior"][1:]}),
            "level 'senior'",
        ),
        (tamper("work_mode_ids", lambda m: {**m.work_mode_ids, "hybrid": []}), "work mode 'hybrid'"),
        (tamper("median_age_days", lambda m: m.median_age_days + 3), "median age"),
        (tamper("share_last_7_days", lambda m: 0.9), "pace"),
        (tamper("skills_named_in", lambda m: m.skills_named_in + 2), "postings naming a skill"),
    ],
)
def test_the_audit_catches_a_wrong_figure_or_wrong_ids(damage, problem):
    postings, readings = market_data()
    market, frame = damage(*framed(postings, readings))
    result = audit(REQUEST, POLICY, frame, market, postings, readings, ATTEMPTS, 30)
    assert any(p.startswith(problem) for p in result.problems), result.problems


def test_the_audit_checks_the_values_the_words_show_and_that_cited_ids_exist():
    postings, readings = market_data()
    market, frame = framed(postings, readings)
    demand = frame.facts[0].model_copy(update={"values": {**frame.facts[0].values, "evidence": "37"}})
    ghost = frame.facts[1].model_copy(update={"ids": [*frame.facts[1].ids, "nope"]})
    outlook = frame.outlook.model_copy(update={"values": {**frame.outlook.values, "employers_30d": "99"}})
    bad = frame.model_copy(update={"facts": [demand, ghost, *frame.facts[2:]], "outlook": outlook})
    problems = audit(REQUEST, POLICY, bad, market, postings, readings, ATTEMPTS, 30).problems
    assert any(p.startswith("shown {evidence} (demand): the brief has '37'") for p in problems)
    assert any(p.startswith(f"{ghost.id}: posting ids exist") for p in problems)
    assert any(p.startswith("outlook: employers in the last 30 days") for p in problems)


# --- The 30-day pace window (D77) ------------------------------------------------------------
def test_a_30_day_search_keeps_every_posting_in_the_pace_window():
    postings = [
        Posting(id="new", title="Data Analyst", company="A", created=NOW),
        Posting(id="edge", title="Data Analyst", company="B", created=NOW - timedelta(days=30.5)),
    ]
    readings = [PostingReading(id=p.id, same_job=True, seniority="unknown") for p in postings]

    def stats(window):
        return market_stats(REQUEST, POLICY, postings, readings, [], ["Data Analyst"], window_days=window)

    assert stats(30).employers_last_30_days == 2  # the search window already held it
    assert stats(60).employers_last_30_days == 1  # the 60-day step: cut at 30 days
    assert stats(None).employers_last_30_days == 1  # unknown window: cut


# --- The appendix and citations --------------------------------------------------------------
def insight(ids, text="x"):
    return Insight(topic="t", text=text, confidence="low", postings=len(ids), basis="b", evidence_ids=ids)


def test_the_appendix_lists_evidence_newest_first_then_postings_cited_only_for_their_level():
    postings, readings = market_data(12)
    market, _ = framed(postings, readings)
    by_id = {p.id: p for p in postings}
    entries = appendix([insight(market.evidence_ids), insight(["p009", "p000"])], market, by_id, "INR")
    assert [e.ref for e in entries][:3] == ["E1", "E2", "E3"]
    assert [e.id for e in entries][:3] == ["p000", "p001", "p002"]  # newest first
    assert entries[-1].id == "p009" and not entries[-1].in_evidence  # another job, still cited
    assert entries[0].insights == [1, 2] and entries[1].insights == [1]
    assert entries[0].pay == "INR 1,000,000 - INR 1,400,000" and entries[1].pay is None  # disclosed only
    assert entries[0].url == "https://www.adzuna.in/details/0"


@pytest.mark.parametrize(
    ("url", "kept"),
    [
        ("https://www.adzuna.in/details/1", True),
        ("https://www.adzuna.co.uk/details/1", True),
        ("https://www.adzuna.com.au/details/1", True),
        ("http://www.adzuna.in/details/1", False),  # not https
        ("https://adzuna.evil.example/details/1", False),
        ("https://www.adzuna.in.evil.example/x", False),
        ("javascript:alert(1)", False),
        ("https://[broken", False),
        (None, False),
    ],
)
def test_only_https_adzuna_links_are_shown(url, kept):
    assert (safe_link(url) is not None) is kept


def test_citations_list_a_few_refs_or_point_to_the_appendix():
    refs = {f"p{i}": f"E{i + 1}" for i in range(20)}
    evidence = [f"E{i + 1}" for i in range(20)]
    assert citation(1, [f"p{i}" for i in range(20)], refs, evidence) == "all 20 evidence postings (E1-E20)"
    assert citation(2, ["p9", "p2", "p10"], refs, evidence) == "E3, E10, E11"
    assert citation(3, [f"p{i}" for i in range(9)], refs, evidence) == "9 postings, marked 3 in the appendix"
    assert citation(4, ["unknown"], refs, evidence) == ""


def test_why_a_posting_was_left_out():
    senior = REQUEST.model_copy(update={"seniority": "senior"})
    posting = Posting(id="a", title="Data Analyst")
    reading = PostingReading(id="a", same_job=True, seniority="entry")
    assert why_left_out(posting, reading, senior, set()) == "another level: entry (requested: senior)"
    assert why_left_out(posting, reading, REQUEST, set()) is None
    assert why_left_out(posting, None, REQUEST, {"a"}) == "not read: its batch got no valid answer"
    other = reading.model_copy(update={"same_job": False})
    assert why_left_out(posting, other, REQUEST, set()).startswith("not the requested job")
    repost = posting.model_copy(update={"repost_of": "b"})
    assert why_left_out(repost, reading, REQUEST, set()) == "a repost of b (counted once)"


def test_the_audit_also_holds_without_a_pay_band_and_with_a_level_requested():
    postings, readings = market_data()
    few_paid = [
        p if p.id in {"p000", "p004"} else p.model_copy(update={"salary_min": None, "salary_max": None})
        for p in postings
    ]
    market, frame = framed(few_paid, readings)
    assert market.salary is None and market.salary_disclosed_ids == ["p000", "p004"]
    pay = next(f for f in frame.facts if f.id == "pay")
    assert pay.ids == ["p000", "p004"]  # cited even without a band
    assert audit(REQUEST, POLICY, frame, market, few_paid, readings, ATTEMPTS, 30).problems == []

    senior = REQUEST.model_copy(update={"seniority": "senior"})
    readings = [
        r.model_copy(update={"seniority": "entry"}) if r.id in {"p001", "p002"} else r for r in readings
    ]
    market = market_stats(senior, POLICY, postings, readings, [], ["Data Analyst"], window_days=30)
    frame = frame_brief(senior, POLICY, market, None, ATTEMPTS)
    levels = next(f for f in frame.facts if f.id == "seniority")
    assert set(levels.ids) - set(market.evidence_ids) == {"p001", "p002"}  # other levels count in the mix
    assert audit(senior, POLICY, frame, market, postings, readings, ATTEMPTS, 30).problems == []


def test_the_audit_mirrors_the_salary_screening_and_skill_employers():
    postings, readings = market_data()
    odd = {"p004": 30_000, "p008": 9_000_000}  # monthly, and an extra zero
    postings = [
        p.model_copy(update={"salary_min": odd[p.id], "salary_max": odd[p.id]}) if p.id in odd else p
        for p in postings
    ]
    market, frame = framed(postings, readings)
    assert (market.salary_not_annual_ids, market.salary_typo_ids) == (["p004"], ["p008"])
    assert audit(REQUEST, POLICY, frame, market, postings, readings, ATTEMPTS, 30).problems == []
    hidden = market.model_copy(update={"salary_typo_ids": []})
    problems = audit(REQUEST, POLICY, frame, hidden, postings, readings, ATTEMPTS, 30).problems
    assert any(p.startswith("salaries left out as typos") for p in problems)
    skills = [market.skills[0].model_copy(update={"employers": 1}), *market.skills[1:]]
    problems = audit(
        REQUEST, POLICY, frame, market.model_copy(update={"skills": skills}), postings, readings, ATTEMPTS, 30
    ).problems  # noqa: E501
    assert any("employers" in p and p.startswith("skill '") for p in problems)


def test_the_audit_checks_adzunas_counts_when_the_market_was_sampled():
    postings, readings = market_data()
    sampled = [
        ATTEMPTS[0].model_copy(
            update={
                "queries": [
                    ATTEMPTS[0].queries[0].model_copy(update={"total_matches": 900, "recent_matches": 400})
                ]
            }
        )
    ]
    market = market_stats(
        REQUEST, POLICY, postings, readings, [], ["Data Analyst"], window_days=30, adzuna_counts=(400, 900)
    )
    frame = frame_brief(REQUEST, POLICY, market, None, sampled)
    assert audit(REQUEST, POLICY, frame, market, postings, readings, sampled, 30).problems == []
    wrong = market.model_copy(update={"recent_matches": 450, "share_last_7_days": 0.5})
    problems = audit(REQUEST, POLICY, frame, wrong, postings, readings, sampled, 30).problems
    assert any(p.startswith("pace: Adzuna's counts") for p in problems)


def test_the_audit_recomputes_the_band_in_the_users_currency_from_the_rate_table():
    postings, readings = market_data()
    usd = REQUEST.model_copy(update={"currency": "USD"})
    market = market_stats(usd, POLICY, postings, readings, [], ["Data Analyst"], window_days=30)
    frame = frame_brief(usd, POLICY, market, None, ATTEMPTS)
    assert frame.converted_pay is not None
    assert audit(usd, POLICY, frame, market, postings, readings, ATTEMPTS, 30).problems == []
    # A wrong formula (the rate the other way round) and a missing conversion are both caught.
    c = frame.converted_pay
    inverted = c.model_copy(update={"low": market.salary.low * 100.0040 / 1.0820})
    problems = audit(
        usd,
        POLICY,
        frame.model_copy(update={"converted_pay": inverted}),
        market,
        postings,
        readings,
        ATTEMPTS,
        30,
    ).problems
    assert any(p.startswith("converted band: low") for p in problems), problems
    dropped = frame.model_copy(update={"converted_pay": None})
    problems = audit(usd, POLICY, dropped, market, postings, readings, ATTEMPTS, 30).problems
    assert any(p.startswith("pay band converted to the user's currency") for p in problems)
