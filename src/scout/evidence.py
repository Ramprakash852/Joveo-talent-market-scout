"""The evidence trail (Phase 12): which postings each insight rests on, and an audit that proves it.

appendix   the postings behind the brief, numbered E1..En (newest first), with the insights that
           cite each one. Title, employer, place, date, disclosed pay and a link only: no ad text.
audit      every figure the brief shows, recomputed here from the postings its ids point to and
           from the LLM's readings of them, then compared. Run on every brief; a mismatch is a bug
           and is printed in the run notes, never hidden (D78).

The audit recounts on its own instead of calling market_stats: it reuses only the RULES (what
counts as the same title, a grounded skill, a fitting level, a disclosed salary), so a bug in the
counting or in the bookkeeping of ids shows up as a mismatch.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from urllib.parse import urlsplit

from scout.analysis.framing import days, is_local, local_places, money, number, percent
from scout.analysis.fx import EUR_RATES, RATES_DATE
from scout.analysis.market import (
    ANNUAL_FLOOR,
    NOT_ANNUAL_BELOW,
    PACE_WINDOW_DAYS,
    RECENT_DAYS,
    TYPO_ABOVE,
    disclosed,
    fits_level,
    is_grounded,
    skill_key,
)
from scout.analysis.postings import fold
from scout.analysis.screening import title_key
from scout.models import (
    AuditResult,
    BriefFrame,
    EvidencePosting,
    HiringRequest,
    Insight,
    MarketStats,
    Posting,
    PostingReading,
    RunPolicy,
    SearchAttempt,
)

# Only links to an Adzuna site are shown (the source stores Adzuna's own ad link, tracking removed).
_ADZUNA_HOST = re.compile(r"^(www\.)?adzuna\.[a-z]{2,3}(\.[a-z]{2})?$")


def safe_link(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return url if parts.scheme == "https" and _ADZUNA_HOST.match(parts.hostname or "") else None


def disclosed_pay(posting: Posting, currency: str) -> str | None:
    if not disclosed(posting):
        return None
    values = sorted({v for v in (posting.salary_min, posting.salary_max) if v})
    return " - ".join(money(v, currency) for v in values)


def place_of(posting: Posting) -> str | None:
    return posting.location or (posting.area[-1] if posting.area else None)


def newest_first(postings: Sequence[Posting]) -> list[Posting]:
    dated = sorted((p for p in postings if p.created), key=lambda p: (-p.created.timestamp(), p.id))
    return dated + sorted((p for p in postings if not p.created), key=lambda p: p.id)


def appendix(
    insights: Sequence[Insight], market: MarketStats, postings: Mapping[str, Posting], currency: str
) -> list[EvidencePosting]:
    """The evidence set (newest first), then any posting an insight cites that is not in it
    (the seniority fact counts the same job at other levels). Unknown ids are left to the audit."""
    evidence = set(market.evidence_ids)
    cited = {i for insight in insights for i in insight.evidence_ids}
    used_in: dict[str, list[int]] = {}
    for number_, insight in enumerate(insights, 1):
        for posting_id in insight.evidence_ids:
            used_in.setdefault(posting_id, []).append(number_)
    first = newest_first([postings[i] for i in evidence if i in postings])
    then = newest_first([postings[i] for i in cited - evidence if i in postings])
    return [
        EvidencePosting(
            ref=f"E{n}",
            id=p.id,
            title=p.title,
            employer=p.company,
            place=place_of(p),
            posted=p.created,
            pay=disclosed_pay(p, currency),
            url=safe_link(p.url),
            in_evidence=p.id in evidence,
            insights=used_in.get(p.id, []),
        )
        for n, p in enumerate(first + then, 1)
    ]


# --- The audit ------------------------------------------------------------------------------
class _Audit:
    def __init__(self) -> None:
        self.checked = 0
        self.problems: list[str] = []

    def same(self, what: str, shown, recomputed) -> None:
        self.checked += 1
        if shown != recomputed:
            self.problems.append(f"{what}: the brief has {shown!r}, the postings give {recomputed!r}")

    def close(self, what: str, shown: float, recomputed: float) -> None:
        self.checked += 1
        if abs(shown - recomputed) > 0.5:
            self.problems.append(f"{what}: the brief has {shown}, the postings give {recomputed}")


def _band(mids: list[float]) -> tuple[float, float, float]:
    if len(mids) >= 10:
        low, median, high = statistics.quantiles(mids, n=4, method="inclusive")
        return low, median, high
    return min(mids), statistics.median(mids), max(mids)


def _midpoint(posting: Posting) -> float:
    values = [v for v in (posting.salary_min, posting.salary_max) if v]
    return sum(values) / len(values)


def _groups(
    audit: _Audit, what: str, counts, ids_pool: Sequence[Posting], key: Callable[[Posting], str]
) -> None:
    """Each Count: its ids share one key, and no other posting in the pool has that key."""
    for count in counts:
        keys = {key(p) for p in ids_pool if p.id in set(count.ids)}
        audit.same(f"{what} '{count.name}': one value behind it", len(keys), 1)
        if len(keys) == 1:
            everyone = sorted(p.id for p in ids_pool if key(p) in keys)
            audit.same(f"{what} '{count.name}': its postings", count.ids, everyone)
        audit.same(f"{what} '{count.name}': count", count.postings, len(count.ids))


def audit(
    request: HiringRequest,
    policy: RunPolicy,
    frame: BriefFrame,
    market: MarketStats,
    postings: Sequence[Posting],
    readings: Sequence[PostingReading],
    attempts: Sequence[SearchAttempt],
    window_days: int | None,
) -> AuditResult:
    """Recompute every figure the brief shows from the postings behind it, and compare."""
    a = _Audit()
    by_id = {p.id: p for p in postings}
    read = {r.id: r for r in readings}
    distinct = [p for p in postings if p.repost_of is None]
    read_postings = [p for p in distinct if p.id in read]
    same_job = [p for p in read_postings if read[p.id].same_job]
    evidence = [p for p in same_job if fits_level(request.seniority, read[p.id].seniority)]
    n = len(evidence)

    # Every id the brief cites is a real posting we collected.
    for fact in frame.facts:
        missing = sorted(set(fact.ids) - set(by_id))
        a.same(f"{fact.id}: posting ids exist", missing, [])

    # The evidence set: the same job at a fitting level, as the LLM read each posting.
    a.same("evidence postings", market.evidence_ids, sorted(p.id for p in evidence))
    a.same("evidence count", market.evidence, n)
    a.same("postings read", market.read, len(read_postings))
    a.same("same job", market.same_job, len(same_job))
    employers = {fold(p.company).strip() for p in evidence if p.company}
    a.same("employers", market.employers, len(employers))

    _groups(a, "employer", market.top_employers, evidence, lambda p: fold(p.company or "").strip())
    _groups(a, "title", market.titles, evidence, lambda p: " ".join(sorted(title_key(p.title))))
    for count in market.skills:
        named = sorted(
            p.id
            for p in evidence
            if any(skill_key(s) == skill_key(count.name) and is_grounded(s, p) for s in read[p.id].skills)
        )
        a.same(f"skill '{count.name}': its postings", count.ids, named)
        a.same(f"skill '{count.name}': count", count.postings, len(named))
        if count.employers is not None:  # one employer's boilerplate counts once in the lead list (D84)
            by = {fold(by_id[i].company).strip() if by_id[i].company else f"#{i}" for i in named}
            a.same(f"skill '{count.name}': employers", count.employers, len(by))
    naming = [p for p in evidence if any(is_grounded(s, p) for s in read[p.id].skills)]
    a.same("postings naming a skill", market.skills_named_in, len(naming))

    levels = Counter(read[p.id].seniority for p in same_job)
    for level, ids in market.level_ids.items():
        a.same(
            f"level '{level}': its postings",
            ids,
            sorted(p.id for p in same_job if read[p.id].seniority == level),
        )
        a.same(f"level '{level}': count", market.seniority_mix.get(level), levels[level])
    modes = Counter(read[p.id].work_mode for p in evidence)
    for mode, ids in market.work_mode_ids.items():
        a.same(
            f"work mode '{mode}': its postings",
            ids,
            sorted(p.id for p in evidence if read[p.id].work_mode == mode),
        )
        a.same(f"work mode '{mode}': count", market.work_mode_mix.get(mode), modes[mode])

    # Pay: employer-disclosed salaries only, re-derived from the postings' own figures.
    paid = [p for p in evidence if disclosed(p)]
    a.same("disclosed salaries", market.salary_disclosed_ids, sorted(p.id for p in paid))
    # The screening rules (D83), applied here on their own: the annual floor, then a quarter and
    # four times the median of what is left.
    mids = {p.id: _midpoint(p) for p in paid}
    floor = ANNUAL_FLOOR.get(request.market.currency, 0)
    low_ids = {i for i, m in mids.items() if m < floor}
    annual = {i: m for i, m in mids.items() if i not in low_ids}
    high_ids: set[str] = set()
    if len(annual) >= 3:
        typical = statistics.median(annual.values())
        low_ids |= {i for i, m in annual.items() if m < NOT_ANNUAL_BELOW * typical}
        high_ids = {i for i, m in annual.items() if m > TYPO_ABOVE * typical}
    kept = {i: m for i, m in annual.items() if i not in low_ids | high_ids}
    a.same("salaries left out as not annual", market.salary_not_annual_ids, sorted(low_ids))
    a.same("salaries left out as typos", market.salary_typo_ids, sorted(high_ids))
    band = market.salary
    a.same(
        "a pay band only from enough usable salaries",
        band is not None,
        len(kept) >= policy.min_disclosed_salaries,
    )
    if band is not None:
        a.same("pay band: its salaries", band.ids, sorted(kept))
        a.same("pay band: salaries left out", band.excluded, len(low_ids) + len(high_ids))
        if kept:
            low, median, high = _band(sorted(kept.values()))
            a.close("pay band: low", band.low, low)
            a.close("pay band: median", band.median, median)
            a.close("pay band: high", band.high, high)

    # The band in the user's currency (D92): recomputed from the recounted band and the rate table
    # itself, not through fx.convert, so a wrong formula there would show here.
    c = frame.converted_pay
    wanted = band is not None and request.currency != band.currency and request.currency in EUR_RATES
    a.same("pay band converted to the user's currency", c is not None, wanted)
    if c is not None and band is not None and kept and wanted:
        rate = EUR_RATES[request.currency] / EUR_RATES[band.currency]
        a.same(
            "converted band: currency and rates date",
            (c.currency, c.rates_date),
            (request.currency, RATES_DATE),
        )
        for what, shown, figure in zip(
            ("low", "median", "high"), (c.low, c.median, c.high), _band(sorted(kept.values())), strict=True
        ):
            a.close(f"converted band: {what}", shown, figure * rate)

    # Recency and pace, counted back from the newest posting found.
    dates = {p.id: p.created for p in evidence if p.created}
    if dates:
        newest = max(dates.values())
        age = {i: (newest - d).total_seconds() / 86400 for i, d in dates.items()}
        a.close("median age (days)", market.median_age_days or 0.0, round(statistics.median(age.values()), 1))
        cut = window_days is None or window_days > PACE_WINDOW_DAYS
        window = [p for p in evidence if not cut or age.get(p.id, 0.0) <= PACE_WINDOW_DAYS]
        dated = [age[p.id] for p in window if p.id in age]
        a.same("postings in the pace window", market.postings_last_30_days, len(window))
        first = attempts[0].queries[0] if attempts and attempts[0].queries else None
        if market.listed_matches:  # a sampled market: pace is Adzuna's own 7-day / 30-day count (D88)
            counts = (first.recent_matches, first.total_matches) if first else (None, None)
            a.same("pace: Adzuna's counts", (market.recent_matches, market.listed_matches), counts)
            if counts[1]:
                a.close(
                    "pace (%)", 100 * (market.share_last_7_days or 0.0), 100 * (counts[0] or 0) / counts[1]
                )
        elif dated:
            pace = sum(x <= RECENT_DAYS for x in dated) / len(dated)
            a.close("pace (%)", 100 * (market.share_last_7_days or 0.0), 100 * pace)

    # The words: each value every fact shows is the figure above, formatted (fact by fact: the
    # same placeholder appears in several facts, and each must be right).
    expected = {
        "evidence": number(n),
        "read": number(len(read_postings)),
        "employers": number(len(employers)),
        "same_job": number(len(same_job)),
        "disclosed": number(len(paid)),
        "skills_named_in": number(len(naming)),
        "salary_covered": number(len(paid)),  # the relevant postings with an employer-disclosed salary
        "skill_covered": number(len(naming)),  # the relevant postings naming a skill
    }
    if attempts and attempts[0].queries and attempts[0].queries[0].total_matches is not None:
        expected["listed"] = number(attempts[0].queries[0].total_matches)
        if attempts[0].queries[0].recent_matches is not None:
            expected["recent_count"] = number(attempts[0].queries[0].recent_matches)
    if market.top_employers and n:
        expected["top_share"] = percent(market.top_employers[0].postings / n)
    if market.median_age_days is not None:
        expected["median_age"] = days(market.median_age_days)
    if band is not None:
        currency = band.currency
        expected |= {
            "pay_low": money(band.low, currency),
            "pay_high": money(band.high, currency),
            "pay_median": money(band.median, currency),
            "pay_n": number(len(band.ids)),
            "disclosed_share": percent(len(paid) / n) if n else "0%",
        }
    if low_ids:
        expected["pay_not_annual"] = number(len(low_ids))
    if high_ids:
        expected["pay_typos"] = number(len(high_ids))
    if band is None and (low_ids or high_ids):
        expected["usable"] = number(len(kept))
    for fact in frame.facts:
        for key, value in fact.values.items():
            if key in expected:
                a.same(f"shown {{{key}}} ({fact.id})", value, expected[key])

    # Each finding cites exactly the postings it rests on (those not checked here are checked
    # through their counts above: employers, titles and skills).
    stated = [p for p in same_job if read[p.id].seniority != "unknown"]
    moded = [p for p in evidence if read[p.id].work_mode != "unknown"]
    expected_ids = {
        "demand": evidence,
        "recency": [] if market.listed_matches else evidence,  # Adzuna's counts cite no postings
        "pay": [p for p in paid if p.id in set(band.ids)] if band is not None else paid,
        "seniority": stated,
        "work_mode": moded,
    }
    for fact in frame.facts:
        if fact.id in expected_ids:
            a.same(f"{fact.id}: the postings it cites", fact.ids, sorted(p.id for p in expected_ids[fact.id]))

    # The requested place alone, when the search widened it: the outlook is judged there.
    judged = evidence
    local = next((f for f in frame.facts if f.id == "local"), None)
    if local is not None:
        places = local_places(request, attempts)
        judged = [p for p in evidence if is_local(p, places)]
        a.same("the requested place: its postings", local.ids, sorted(p.id for p in judged))
        a.same("shown {local_evidence}", local.values.get("local_evidence"), number(len(judged)))
    if judged:
        dated = {p.id: p.created for p in judged if p.created}
        newest = max(dated.values(), default=None)
        cut = (window_days is None or window_days > PACE_WINDOW_DAYS) and newest is not None
        recent = [
            p
            for p in judged
            if not cut
            or p.id not in dated
            or (newest - dated[p.id]).total_seconds() / 86400 <= PACE_WINDOW_DAYS
        ]
        hiring = {fold(p.company).strip() for p in recent if p.company}
        a.same(
            "outlook: employers in the last 30 days",
            frame.outlook.values.get("employers_30d"),
            number(len(hiring)),
        )
    return AuditResult(checked=a.checked, problems=a.problems)


def why_left_out(
    posting: Posting, reading: PostingReading | None, request: HiringRequest, unread: set[str]
) -> str | None:
    """Why a collected posting is not in the evidence set (None: it is)."""
    if posting.repost_of:
        return f"a repost of {posting.repost_of} (counted once)"
    if reading is None:
        return "not read: its batch got no valid answer" if posting.id in unread else "not read"
    if not reading.same_job:
        return "not the requested job (the LLM's reading of its title and text)"
    if not fits_level(request.seniority, reading.seniority):
        return f"another level: {reading.seniority} (requested: {request.seniority})"
    return None
