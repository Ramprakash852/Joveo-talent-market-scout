"""The market numbers, computed in Python from the postings and the LLM's readings (Phase 9).

Pure functions, no LLM and no I/O: every figure in the brief comes from here, with the ids of
the postings behind it (the evidence trail, Phase 12). The LLM only answered questions about
each posting's text (PostingReading); this module decides what counts and how.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence

from scout.analysis.postings import fold
from scout.analysis.screening import title_key
from scout.models import (
    Count,
    HiringRequest,
    MarketStats,
    Posting,
    PostingReading,
    RunPolicy,
    SalaryBand,
    TitleYield,
)

TOP_SKILLS = 10
TOP_TITLES = 5
TOP_EMPLOYERS = 5
PACE_WINDOW_DAYS = 30  # pace and the outlook's employer count look at the 30 days before the newest
RECENT_DAYS = 7
# Salaries are assumed annual (every disclosed figure recorded so far looked annual). A figure is
# left out, and counted, when it is probably not an annual salary (D83):
#  - under the currency's ANNUAL_FLOOR: no full-time annual salary is that low, so it is probably
#    hourly, daily or monthly (we do not convert: that would mean guessing the hours);
#  - under a quarter of the median of the others: probably monthly;
#  - over 4 times the median: probably a typo (an extra zero).
# ASSUMPTION: the floors are rough lower bounds for a full-time annual salary in each currency.
ANNUAL_FLOOR = {
    "USD": 10_000, "GBP": 8_000, "EUR": 8_000, "CAD": 12_000, "AUD": 15_000, "NZD": 15_000,
    "CHF": 20_000, "SGD": 10_000, "INR": 60_000, "BRL": 12_000, "MXN": 50_000, "PLN": 25_000,
    "ZAR": 30_000,
}  # fmt: skip
NOT_ANNUAL_BELOW = 0.25
TYPO_ABOVE = 4.0
# Spellings of the same skill. Small and explicit on purpose: anything not listed is counted
# under its own (folded) name.
SKILL_ALIASES = {
    "msexcel": "excel",
    "microsoftexcel": "excel",
    "advancedexcel": "excel",
    "microsoftpowerbi": "powerbi",
    "mspowerbi": "powerbi",
    "js": "javascript",
    "reactjs": "react",  # React.js, ReactJS
    "golang": "go",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "ml": "machinelearning",
    "googlecloud": "gcp",
    "googlecloudplatform": "gcp",
    "amazonwebservices": "aws",
    "bi": "businessintelligence",
    "ai": "artificialintelligence",
    "dataanalytics": "analytics",  # one broad area: "Data Analytics" and "analytics" (D96)
}
# Skills that name a broad capability area or field rather than a tool or technique. They are
# counted like any skill (the postings do name them); the brief and the hiring plan show them apart
# from concrete skills such as SQL or Power BI. Small and explicit: anything not listed is concrete.
BROAD_AREAS = {
    "analytics",  # also "Data Analytics" (an alias above)
    "dataanalysis",
    "businessintelligence",
    "artificialintelligence",
    "datascience",
    "datamanagement",
    "applicationdevelopment",
    "softwaredevelopment",
    "reporting",
}


# --- Skills: grounded in the text, counted once per posting ---------------------------------
def squash(text: str) -> str:
    """Folded, with only letters, digits, '+' and '#': 'Power BI' and 'PowerBI' -> 'powerbi'."""
    return re.sub(r"[^\w+#]|_", "", fold(text))


def skill_key(name: str) -> str:
    key = squash(name)
    return SKILL_ALIASES.get(key, key)


def is_broad_area(skill: str) -> bool:
    """'Data Analytics' or 'BI' (a capability area), not 'SQL' or 'Power BI' (a concrete skill)."""
    return skill_key(skill) in BROAD_AREAS


def is_grounded(skill: str, posting: Posting) -> bool:
    """The skill is written in the posting's title or text. A short name ('R', 'Go') must be a
    whole word, or it would 'appear' inside almost any text."""
    text = f"{posting.title} {posting.description}"
    folded, squashed = fold(text), squash(text)

    def written(name: str) -> bool:
        if len(name) <= 2:
            return re.search(rf"(?<![\w+#]){re.escape(name)}(?![\w+#])", folded) is not None
        return name in squashed

    # Any spelling of the same skill: 'BI' and 'Business Intelligence' ground each other.
    key = skill_key(skill)
    spellings = {squash(skill), key} | {alias for alias, target in SKILL_ALIASES.items() if target == key}
    return any(written(name) for name in spellings if name)


def grounded_skills(reading: PostingReading, posting: Posting) -> tuple[list[str], int]:
    """(skills written in the posting, how many the model gave that are not)."""
    kept = [s for s in reading.skills if is_grounded(s, posting)]
    return kept, len(reading.skills) - len(kept)


# --- Levels ---------------------------------------------------------------------------------
def fits_level(requested: str, read: str) -> bool:
    """Does a posting's level fit the request? Unknown always fits: most titles name no level."""
    return requested == "any" or read == "unknown" or read == requested


# --- Salary ---------------------------------------------------------------------------------
def _midpoint(posting: Posting) -> float | None:
    values = [v for v in (posting.salary_min, posting.salary_max) if v]
    return sum(values) / len(values) if values else None


def disclosed(posting: Posting) -> bool:
    """An employer-disclosed salary: never Adzuna's estimate (D12, D56)."""
    return not posting.salary_is_predicted and _midpoint(posting) is not None


def screen_salaries(
    postings: Sequence[Posting], currency: str
) -> tuple[dict[str, float], list[str], list[str]]:
    """(usable annual midpoints by id, ids probably not annual, ids probably typos)."""
    mids = {p.id: m for p in postings if disclosed(p) and (m := _midpoint(p)) is not None}
    floor = ANNUAL_FLOOR.get(currency, 0)
    not_annual = {i for i, m in mids.items() if m < floor}
    annual = {i: m for i, m in mids.items() if i not in not_annual}
    typos: set[str] = set()
    if len(annual) >= 3:  # the relative checks need a median to compare with
        typical = statistics.median(annual.values())
        not_annual |= {i for i, m in annual.items() if m < NOT_ANNUAL_BELOW * typical}
        typos = {i for i, m in annual.items() if m > TYPO_ABOVE * typical}
    kept = {i: m for i, m in annual.items() if i not in not_annual | typos}
    return kept, sorted(not_annual), sorted(typos)


def salary_band(postings: Sequence[Posting], currency: str, policy: RunPolicy) -> SalaryBand | None:
    """A band from disclosed annual salaries: the median of midpoints, with p25-p75 when there are
    10 or more, min-max when 3-9, and no band below policy.min_disclosed_salaries (P6)."""
    kept, not_annual, typos = screen_salaries(postings, currency)
    if len(kept) < policy.min_disclosed_salaries:
        return None
    values = sorted(kept.values())
    n = len(values)
    if n >= 10:
        low, median, high = statistics.quantiles(values, n=4, method="inclusive")
        basis = "p25-p75"
    else:
        low, median, high = values[0], statistics.median(values), values[-1]
        basis = "min-max"
    return SalaryBand(
        currency=currency,
        disclosed=n,
        excluded=len(not_annual) + len(typos),
        low=low,
        median=median,
        high=high,
        basis=basis,
        confidence="low" if n < 10 else "medium" if n < 30 else "high",
        ids=sorted(kept),
        excluded_not_annual=len(not_annual),
        excluded_high=len(typos),
    )


# --- Counting -------------------------------------------------------------------------------
def _counts(groups: dict[str, list[str]], names: dict[str, str], total: int, top: int) -> list[Count]:
    """Most common first (ties by name), each with its share of `total` and the ids behind it."""
    ranked = sorted(groups.items(), key=lambda item: (-len(item[1]), names[item[0]]))
    return [
        Count(name=names[key], postings=len(ids), share=len(ids) / total if total else 0.0, ids=sorted(ids))
        for key, ids in ranked[:top]
    ]


def _display_names(spellings: dict[str, Counter]) -> dict[str, str]:
    """The most common spelling of each key (ties by spelling, so the result is stable)."""
    return {key: min(c, key=lambda s: (-c[s], s)) for key, c in spellings.items()}


def _employers(postings: Iterable[Posting]) -> int:
    """Distinct employers; a posting without one counts as its own (it cannot be shown to repeat)."""
    return len({fold(p.company).strip() if p.company else f"#{p.id}" for p in postings})


def _ids_by(postings: Iterable[Posting], key) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for posting in postings:
        groups[key(posting)].append(posting.id)
    return {k: sorted(v) for k, v in groups.items()}


def market_stats(
    request: HiringRequest,
    policy: RunPolicy,
    postings: Iterable[Posting],
    readings: Iterable[PostingReading],
    unread_ids: Iterable[str],
    searched_titles: Sequence[str],
    read_by: Mapping[str, int] | None = None,
    window_days: int | None = None,
    adzuna_counts: tuple[int, int] | None = None,
) -> MarketStats:
    """Every number the brief may use. The evidence set is the distinct postings the LLM read as
    the same job, at a level that fits the request. `window_days`: the longest search window
    used; when it is at most 30 days, the search itself kept every posting in the pace window.
    `adzuna_counts`: (ads in the last 7 days, ads in the last 30 days) by Adzuna's own count, for a
    sampled market: pace then comes from them, not from the pages we happened to read (D88)."""
    distinct = [p for p in postings if p.repost_of is None]
    read = {r.id: r for r in readings}  # one per posting; the last wins if a batch was re-read
    by_id = {p.id: p for p in distinct}
    read_postings = [p for p in distinct if p.id in read]
    same_job = [p for p in read_postings if read[p.id].same_job]
    evidence = [p for p in same_job if fits_level(request.seniority, read[p.id].seniority)]
    n = len(evidence)

    # Which searched title found what (a variant may bring the same job, or only noise).
    same_job_ids = {p.id for p in same_job}
    by_title = []
    for title in searched_titles:
        found = [p for p in distinct if (p.matched_query or "").casefold() == title.casefold()]
        by_title.append(
            TitleYield(title=title, found=len(found), same_job=sum(p.id in same_job_ids for p in found))
        )

    titles: dict[str, list[str]] = defaultdict(list)
    title_spellings: dict[str, Counter] = defaultdict(Counter)
    skills: dict[str, list[str]] = defaultdict(list)
    skill_spellings: dict[str, Counter] = defaultdict(Counter)
    named_in, dropped = 0, 0
    for posting in evidence:
        key = " ".join(sorted(title_key(posting.title)))
        titles[key].append(posting.id)
        title_spellings[key][posting.title] += 1
        kept, lost = grounded_skills(read[posting.id], posting)
        dropped += lost
        named_in += bool(kept)
        for key, spelling in {skill_key(s): s for s in kept}.items():  # each skill once per posting
            skills[key].append(posting.id)
            skill_spellings[key][spelling] += 1

    employers: dict[str, list[str]] = defaultdict(list)
    employer_names: dict[str, Counter] = defaultdict(Counter)
    for posting in evidence:
        if posting.company:
            employers[fold(posting.company).strip()].append(posting.id)
            employer_names[fold(posting.company).strip()][posting.company] += 1
    top_employers = _counts(employers, _display_names(employer_names), n, TOP_EMPLOYERS)

    # Ages count back from the newest posting found, so an offline replay is not "old" (D67).
    dates = [p.created for p in evidence if p.created]
    newest = max(dates, default=None)
    age = {p.id: (newest - p.created).total_seconds() / 86400 for p in evidence if p.created and newest}
    ages = sorted(age.values())
    # Undated postings cannot be shown to be old, so they count as recent demand; Adzuna dates every ad.
    # A 30-day search already holds only the last 30 days: cutting again from the newest posting
    # would drop an ad posted 30.5 days before it but inside Adzuna's window (D77). Cut only when
    # the search looked further back (the 60-day broadening step), or when the window is unknown.
    if window_days is not None and window_days <= PACE_WINDOW_DAYS:
        last_30 = evidence
    else:
        last_30 = [p for p in evidence if age.get(p.id, 0.0) <= PACE_WINDOW_DAYS]
    dated_30 = [age[p.id] for p in last_30 if p.id in age]

    _, not_annual, typos = screen_salaries(evidence, request.market.currency)
    return MarketStats(
        distinct=len(distinct),
        read=len(read_postings),
        not_read=len({i for i in unread_ids if i in by_id} - set(read)),
        same_job=len(same_job),
        evidence=n,
        evidence_ids=sorted(p.id for p in evidence),
        by_title=by_title,
        titles=_counts(titles, _display_names(title_spellings), n, TOP_TITLES),
        skills=[
            c.model_copy(update={"employers": _employers(by_id[i] for i in c.ids)})
            for c in _counts(skills, _display_names(skill_spellings), n, TOP_SKILLS)
        ],
        skills_named_in=named_in,
        skills_dropped=dropped,
        salary=salary_band(evidence, request.market.currency, policy),
        salary_disclosed=sum(disclosed(p) for p in evidence),
        salary_disclosed_ids=sorted(p.id for p in evidence if disclosed(p)),
        salary_not_annual_ids=not_annual,
        salary_typo_ids=typos,
        salary_estimates_ignored=sum(p.salary_is_predicted and _midpoint(p) is not None for p in evidence),
        employers=len(employers),
        top_employer=top_employers[0] if top_employers else None,
        top_employers=top_employers,
        newest_posting=newest,
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        postings_last_30_days=len(last_30),
        employers_last_30_days=len({fold(p.company).strip() for p in last_30 if p.company}),
        share_last_7_days=(
            adzuna_counts[0] / adzuna_counts[1]
            if adzuna_counts and adzuna_counts[1]
            else sum(a <= RECENT_DAYS for a in dated_30) / len(dated_30)
            if dated_30
            else None
        ),
        recent_matches=adzuna_counts[0] if adzuna_counts and adzuna_counts[1] else None,
        listed_matches=adzuna_counts[1] if adzuna_counts and adzuna_counts[1] else None,
        seniority_mix=dict(Counter(read[p.id].seniority for p in same_job)),
        level_ids=_ids_by(same_job, lambda p: read[p.id].seniority),
        work_mode_mix=dict(Counter(read[p.id].work_mode for p in evidence)),
        work_mode_ids=_ids_by(evidence, lambda p: read[p.id].work_mode),
        read_by=dict(read_by or {}),
    )
