"""Framing the brief: what the brief may say, decided in Python before the LLM writes.

Pure functions, no LLM and no I/O. From the market numbers they build:
  facts     each finding, with its values as {placeholders}, the postings behind it, its
            confidence (one rule for every finding, D72) and the posting ids;
  outlook   the hiring-outlook label from a fixed rule on demand signals (D20, D73);
  options   the job titles the LLM may recommend, and the skills to lead the ad with.
The LLM then chooses which facts matter and words them; it never counts (D71).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from scout.analysis.fx import RATES_DATE, RATES_SOURCE, convert, rate_text
from scout.analysis.market import PACE_WINDOW_DAYS, RECENT_DAYS, is_broad_area
from scout.analysis.postings import fold, place_head
from scout.models import (
    BriefFrame,
    Confidence,
    ConvertedPay,
    Count,
    EvidenceStatus,
    Fact,
    HiringRequest,
    MarketStats,
    Outlook,
    OutlookLabel,
    Posting,
    RunPolicy,
    SearchAttempt,
)

# --- Confidence: one rule for every finding (D72) -------------------------------------------
# The cut-offs match the salary band (D66) and the "enough postings" check (D61). A share
# measured on 30 postings is within about +-18 points (95%); on 10, about +-31.
HIGH_FROM = 30
MEDIUM_FROM = 10
PARTIAL_BELOW = 0.5  # a finding about under half of the evidence set is partial evidence
UNREAD_FROM = 0.2  # this share of postings unread makes every finding less certain
_LEVELS: tuple[Confidence, ...] = ("low", "medium", "high")


def confidence(
    n: int,
    *,
    covers: tuple[int, int] | None = None,
    widened: bool = False,
    unread_share: float = 0.0,
    what: tuple[str, str] = ("posting", "postings"),
    pool: str = "",
) -> tuple[Confidence, str]:
    """(confidence, why). By the number of postings behind the finding: high from 30, medium
    from 10, low below. One level lower (once, however many apply) when the finding covers
    under half of the evidence set, includes postings from a widened place, or 20% or more of
    the postings could not be read. `what` names the counted postings (singular, plural), e.g.
    "salary-covered posting(s)"; `pool` the set they are part of, e.g. "relevant"."""
    level = 2 if n >= HIGH_FROM else 1 if n >= MEDIUM_FROM else 0
    count = f"{n} {what[n != 1]}"
    lower = []  # each reason to lower the level; it drops one level however many there are
    partial = covers is not None and covers[1] and covers[0] / covers[1] < PARTIAL_BELOW
    if partial:
        of = f"of the {covers[1]}{f' {pool}' if pool else ''} (partial)"
        if covers[0] == n:
            count += f" {of}"  # "3 salary-covered postings of the 45 relevant (partial)"
        else:
            lower.append(f"{covers[0]} {of}")
    if widened:
        lower.append("includes postings from a wider area")
    if unread_share >= UNREAD_FROM:
        lower.append(f"{unread_share:.0%} of postings could not be read")
    if partial or lower:
        level = max(0, level - 1)
    return _LEVELS[level], "; ".join([count, *lower])


# --- Formatting: every value the text shows is a string made here ---------------------------
def number(n: int) -> str:
    return f"{n:,}"


def percent(share: float) -> str:
    return f"{share:.0%}"


def money(value: float, currency: str) -> str:
    """Rounded to the nearest thousand for display; brief.json keeps the exact figures."""
    shown = round(value, -3) if value >= 10_000 else round(value)
    return f"{currency} {shown:,.0f}"


def days(value: float) -> str:
    whole = round(value)
    return "less than a day" if value < 1 else f"{whole} day{'' if whole == 1 else 's'}"


def counts(items: Iterable[Count]) -> str:
    return ", ".join(f"{c.name} ({c.postings})" for c in items)


def skill_counts(items: Iterable[Count]) -> str:
    """'SQL (5)'; when fewer employers than postings: 'AI (2 postings, 1 employer)' (D84); a broad
    area says so: 'Analytics (3 postings; a broad area)' (D96)."""

    def one(c: Count) -> str:
        broad = is_broad_area(c.name)
        if c.employers is not None and c.employers < c.postings:
            counts = f"{c.postings} postings, {c.employers} employer{'' if c.employers == 1 else 's'}"
        elif broad:
            counts = f"{c.postings} posting{'' if c.postings == 1 else 's'}"
        else:
            return f"{c.name} ({c.postings})"
        return f"{c.name} ({counts}{'; a broad area' if broad else ''})"

    return ", ".join(one(c) for c in items)


def _left_out(market: MarketStats, values: dict[str, str]) -> str:
    """'; 2 left out as probably hourly or monthly; 1 left out as probably a typo' (D83)."""
    text = ""
    if market.salary_not_annual_ids:
        values["pay_not_annual"] = number(len(market.salary_not_annual_ids))
        text += "; {pay_not_annual} left out as probably hourly or monthly"
    if market.salary_typo_ids:
        values["pay_typos"] = number(len(market.salary_typo_ids))
        text += "; {pay_typos} left out as probably typos"
    return text


# --- Where the evidence comes from ----------------------------------------------------------
def offline_source(attempts: Sequence[SearchAttempt]) -> str | None:
    """The recordings an offline run replayed, e.g. "offline recordings (2026-12-13)"; None when
    the run searched Adzuna live. Offline counts are of the saved ads, never the market's."""
    return next((a.source for a in attempts if a.source.startswith("offline")), None)


def place_widened(attempts: Sequence[SearchAttempt]) -> bool:
    """Did a broadened search look beyond the first search's place (D60)?"""
    return any(place_head(a.where) != place_head(attempts[0].where) for a in attempts[1:])


def local_places(request: HiringRequest, attempts: Sequence[SearchAttempt]) -> set[str]:
    places = {place_head(request.location)}
    if attempts:
        places.add(place_head(attempts[0].where))
    return places - {""}


def is_local(posting: Posting, places: set[str]) -> bool:
    """In the requested place: its area path ('India > Karnataka > Bangalore') or its location
    names it. 'Austin, Texas' is local to a 'Texas' request; it is not local to 'Dallas'."""
    names = {fold(part).strip() for part in posting.area} | {place_head(posting.location or "")}
    return bool(names & places)


# --- The hiring outlook (D20; thresholds D73) -----------------------------------------------
# We see demand (postings), never supply (candidates), so the rule is crude and says so.
LABELS: tuple[OutlookLabel, ...] = ("Favourable", "Competitive", "Hard to fill")
FEW_EMPLOYERS = 10  # fewer employers hiring than this: Favourable
MANY_EMPLOYERS = 75  # this many or more: Hard to fill (calibrated on one market only: Bangalore)
CONCENTRATED = 0.5  # one employer with half the postings is bulk hiring, not competition
HOT_PACE = 0.40  # share posted in the last 7 of 30 days (steady demand: about 23%)
PACE_MIN_POSTINGS = 10  # pace from fewer dated postings is noise


def hiring_outlook(
    request: HiringRequest,
    stats: MarketStats,
    place: str,
    *,
    unread_share: float = 0.0,
    sample: tuple[int, int] | None = None,
) -> Outlook:
    """The label from demand signals in the requested place (`stats`), by a fixed rule:
    employers posting in the last 30 days set the level; one dominant employer moves it one
    step easier; a senior or lead request, and a hot pace, each move it one step harder."""
    employers = stats.employers_last_30_days
    level = 0 if employers < FEW_EMPLOYERS else 1 if employers < MANY_EMPLOYERS else 2
    values = {"employers_30d": number(employers), "pace_window": f"{PACE_WINDOW_DAYS} days"}
    # A sampled market (D88): the employers in our sample are a lower bound, so this step can only
    # under-call the level, never over-call it.
    at_least = (
        f"at least {number(employers)} employers (in the {number(sample[0])} of {number(sample[1])} ads "
        "we read)"
        if sample
        else None
    )
    steps = [
        f"{at_least or f'{employers} employers'} posted this job in {place} in the {PACE_WINDOW_DAYS} days "
        f"before the newest posting: {LABELS[level]} (under {FEW_EMPLOYERS} Favourable, {FEW_EMPLOYERS}-"
        f"{MANY_EMPLOYERS - 1} Competitive, {MANY_EMPLOYERS} or more Hard to fill)"
    ]
    reason = ["{employers_30d} employers posted this job in {place} in the last {pace_window}"]
    base = LABELS[level]
    base_reason = (
        f"{at_least or f'{employers} employers'} posted this job in {place} in the {PACE_WINDOW_DAYS} days "
        f"before the newest posting; the configured ranges are under {FEW_EMPLOYERS} Favourable, "
        f"{FEW_EMPLOYERS}-{MANY_EMPLOYERS - 1} Competitive and {MANY_EMPLOYERS} or more Hard to fill"
    )
    if stats.evidence == 0:
        steps.append("no postings for this job were found, so the label is a default, not evidence")
        base_reason += " (no postings for this job were found, so this is a default, not evidence)"
    adjustments: list[str] = []

    def move(by: int, why: str) -> None:
        """One step harder (+1) or easier (-1), within the three labels, and say what it did."""
        nonlocal level
        after = min(2, max(0, level + by))
        way, end = ("harder", "hardest") if by > 0 else ("easier", "easiest")
        if after == level:
            adjustments.append(
                f"{why}: one level {way}, but {LABELS[level]} is already the {end}, so no change"
            )
        else:
            adjustments.append(f"{why}: one level {way} ({LABELS[level]} → {LABELS[after]})")
        level = after

    top = stats.top_employers[0] if stats.top_employers else None
    if top is not None and top.share >= CONCENTRATED and level > 0:
        move(
            -1,
            f"One employer, {top.name}, has {top.share:.0%} of the postings (bulk hiring rather than many "
            f"competing; the configured threshold is {CONCENTRATED:.0%})",
        )
        values |= {"top_employer": top.name, "top_employer_share": percent(top.share)}
        steps.append(
            f"{top.name} has {top.share:.0%} of the postings: one employer's bulk hiring rather than "
            "many competing, so one step easier"
        )
        reason.append("{top_employer} alone has {top_employer_share} of the postings")

    if request.seniority in ("senior", "lead"):
        move(+1, f"A {request.seniority} hire, which the rule assumes is scarcer")
        values["level"] = request.seniority
        steps.append(
            f"a {request.seniority} hire: experienced people are scarcer (an assumption), so one step harder"
        )
        reason.append("this is a {level} hire, where candidates are scarcer")

    pace = stats.share_last_7_days
    pace_base = stats.listed_matches or stats.postings_last_30_days  # Adzuna's count when sampled
    # What the share is of: the source's own counts for a sampled market (D88), else our postings.
    pool = (
        f"the ads listed for the title in the last {PACE_WINDOW_DAYS} days (the source's own counts)"
        if stats.listed_matches
        else f"the relevant postings from the last {PACE_WINDOW_DAYS} days"
    )
    activity = f"Not used: fewer than {PACE_MIN_POSTINGS} dated postings in the last {PACE_WINDOW_DAYS} days"
    if pace is not None and pace_base >= PACE_MIN_POSTINGS:
        steady = RECENT_DAYS / PACE_WINDOW_DAYS  # the share if hiring were spread evenly
        values |= {"recent_pace": percent(pace), "recent": f"{RECENT_DAYS} days", "steady": percent(steady)}
        share = (
            f"{pace:.0%} of {pool} appeared in the last {RECENT_DAYS} days; the configured high-activity "
            f"threshold is {HOT_PACE:.0%} (steady hiring would give about {steady:.0%})"
        )
        activity = f"{'High' if pace >= HOT_PACE else 'Normal'}: {share}"
        if pace >= HOT_PACE:
            move(
                +1,
                "Recent activity is high, which the configured rule reads as more employers competing for "
                "the same people (it does not show that hiring is harder)",
            )
            steps.append(
                f"{pace:.0%} of the last {PACE_WINDOW_DAYS} days' postings appeared in the last "
                f"{RECENT_DAYS} days ({HOT_PACE:.0%} or more; steady hiring gives about {steady:.0%}), "
                "so one step harder"
            )
            reason.append("{recent_pace} of them appeared in the last {recent}")
        else:
            steps.append(
                f"pace: {pace:.0%} in the last {RECENT_DAYS} days (steady hiring gives about {steady:.0%}), "
                f"under {HOT_PACE:.0%}: no change"
            )
    else:
        steps.append(f"pace not used: fewer than {PACE_MIN_POSTINGS} dated postings in the last 30 days")

    label, why = confidence(
        stats.evidence, unread_share=unread_share, what=("relevant posting", "relevant postings")
    )
    capped: Confidence = "medium" if label == "high" else label  # demand only: we cannot see supply
    return Outlook(
        label=LABELS[level],
        confidence=capped,
        postings=stats.evidence,
        values=values,
        steps=steps,
        reason="; ".join(reason) + ".",
        base=base,
        base_reason=base_reason,
        activity=activity,
        adjustments=adjustments,
        basis=f"{why} from {number(stats.employers)} employers; never above medium, because postings show "
        "demand, not how many candidates there are",
    )


# --- Facts ----------------------------------------------------------------------------------
def build_facts(
    request: HiringRequest,
    policy: RunPolicy,
    market: MarketStats,
    local: MarketStats | None,
    attempts: Sequence[SearchAttempt],
    *,
    unread_share: float = 0.0,
) -> list[Fact]:
    """Everything the brief may say about the market, most important first. `local` is the
    requested place alone, given only when the search widened the place (D60)."""
    n = market.evidence
    if n == 0:
        return []  # nothing to say: the banner and the run notes explain why
    widened = local is not None
    currency = market.salary.currency if market.salary else request.market.currency
    facts: list[Fact] = []

    def add(fact_id: str, topic: str, statement: str, values: dict[str, str], postings: int, ids, **rule):
        rule.setdefault("widened", widened)
        source = rule.pop("source", None)  # what the count is of, when not postings we read
        level, basis = confidence(postings, unread_share=unread_share, **rule)
        basis = source or basis
        facts.append(
            Fact(
                id=fact_id,
                topic=topic,
                statement=statement,
                values=values,
                postings=postings,
                confidence=level,
                basis=basis,
                ids=sorted(ids),
            )
        )

    evidence = number(n)
    relevant = ("relevant posting", "relevant postings")  # the evidence: every figure is about them
    values = {
        "evidence": evidence,
        "read": number(market.read),
        "employers": number(market.employers),
        "salary_covered": number(market.salary_disclosed),  # for the summary: how strong pay is
        "skill_covered": number(market.skills_named_in),  # and skills
    }
    statement = (
        "Of the {read} postings read, {evidence} are relevant (this job at the requested level), "
        "from {employers} employers."
    )
    first = attempts[0] if attempts else None
    listed = first.queries[0].total_matches if first and first.queries else None
    offline = offline_source(attempts) is not None
    if first is not None and listed is not None:
        values |= {"listed": number(listed), "window": f"{first.max_days_old} days"}
        listing = (
            "{listed} saved ads have {role} in the title"  # offline: not the market's size
            if offline
            else "Adzuna lists {listed} ads with {role} in the title"
        )
        # Relevant first, the listing after and "separately": it is not a total they are part of (D96).
        statement += (
            " Separately, " + listing + " in {place} for the last {window}, counted before duplicates are "
            "removed or any ad is read."
        )
    add("demand", "Demand and volume", statement, values, n, market.evidence_ids, what=relevant)

    if local is not None:
        values = {
            "local_evidence": number(local.evidence),
            "evidence": evidence,
            "local_employers": number(local.employers),
        }
        add(
            "local",
            "The requested place alone",
            "In {place} itself, {local_evidence} of the {evidence} postings are this job, from "
            "{local_employers} employers; the rest come from the wider search.",
            values,
            local.evidence,
            local.evidence_ids,
            widened=False,
            what=relevant,
        )

    if market.top_employers:
        top = market.top_employers[:3]
        values = {
            "top_employers": counts(top),
            "top_share": percent(top[0].share),
            "employers": number(market.employers),
        }
        add(
            "employers",
            "Top hiring employers",
            "The most active employers are {top_employers}; the largest has {top_share} of the postings, "
            "out of {employers} employers in all.",
            values,
            n,
            {i for c in top for i in c.ids},
            what=relevant,
        )

    if market.listed_matches:  # sampled: the pages we read cannot show the market's age (D88)
        values = {
            "recent_count": number(market.recent_matches or 0),
            "listed": number(market.listed_matches),
            "pace": percent(market.share_last_7_days or 0.0),
            "pace_window": f"{PACE_WINDOW_DAYS} days",
            "recent": f"{RECENT_DAYS} days",
            "steady": percent(RECENT_DAYS / PACE_WINDOW_DAYS),
        }
        add(
            "recency",
            "How recent",
            "{recent_count} of the {listed} "
            + ("saved ads" if offline else "ads Adzuna lists")
            + " for the last {pace_window} were posted in the last {recent} ({pace}); steady hiring would "
            "give about {steady}.",
            values,
            market.listed_matches,
            [],  # whole-list counts, not postings we read
            widened=False,
            source=("counts of the saved ads" if offline else "Adzuna's own counts")
            + f": {number(market.recent_matches or 0)} and {number(market.listed_matches)} ads",
        )
    elif market.median_age_days is not None:
        values = {"median_age": days(market.median_age_days)}
        statement = "The median posting is {median_age} old, counted back from the newest posting found."
        if market.share_last_7_days is not None:
            values |= {
                "pace": percent(market.share_last_7_days),
                "pace_window": f"{PACE_WINDOW_DAYS} days",
                "recent": f"{RECENT_DAYS} days",
                "steady": percent(RECENT_DAYS / PACE_WINDOW_DAYS),
            }
            statement += (
                " {pace} of the postings from the last {pace_window} appeared in the last {recent}; "
                "steady hiring would give about {steady}."
            )
        add("recency", "How recent", statement, values, n, market.evidence_ids, what=relevant)

    band = market.salary
    if band is not None:
        values = {
            "pay_low": money(band.low, currency),
            "pay_high": money(band.high, currency),
            "pay_median": money(band.median, currency),
            "pay_n": number(band.disclosed),
            "pay_basis": "the middle 50%" if band.basis == "p25-p75" else "the full range",
            "disclosed_share": percent(market.salary_disclosed / n),
            "evidence": evidence,
        }
        detail = "{pay_basis} of {pay_n} salaries, median {pay_median}"
        detail += _left_out(market, values)
        add(
            "pay",
            "Pay",
            "Where employers disclose pay, it runs from {pay_low} to {pay_high} a year (" + detail + "). "
            "{disclosed_share} of the {evidence} relevant postings disclose pay.",
            values,
            band.disclosed,
            band.ids,
            covers=(market.salary_disclosed, n),
            what=("salary-covered posting", "salary-covered postings"),
            pool="relevant",
        )
    else:
        values = {"disclosed": number(market.salary_disclosed), "evidence": evidence}
        left_out = len(market.salary_not_annual_ids) + len(market.salary_typo_ids)
        if market.salary_disclosed and left_out:
            values |= {
                "usable": number(market.salary_disclosed - left_out),
                "min_salaries": number(policy.min_disclosed_salaries),
            }
            statement = (
                "{disclosed} of the {evidence} relevant postings disclose a salary, but only {usable} look "
                "like comparable annual figures (" + _left_out(market, values).lstrip("; ") + "): too few "
                "for a pay band, which needs at least {min_salaries} salaries."
            )
        elif market.salary_disclosed:
            values["min_salaries"] = number(policy.min_disclosed_salaries)
            statement = (
                "Only {disclosed} of the {evidence} relevant postings disclose a salary: too few for a pay "
                "band, which needs at least {min_salaries} salaries."
            )
        else:
            statement = "None of the {evidence} relevant postings disclose a salary, so there is no pay band."
        add(
            "pay",
            "Pay",
            statement,
            values,
            market.salary_disclosed,
            market.salary_disclosed_ids,
            covers=(market.salary_disclosed, n),
            what=("salary-covered posting", "salary-covered postings"),
            pool="relevant",
        )

    named = market.skills_named_in
    if named:
        top = market.skills[:5]
        values = {"skills_named_in": number(named), "evidence": evidence, "top_skills": skill_counts(top)}
        add(
            "skills",
            "Skills",
            "{skills_named_in} of the {evidence} relevant postings name skills; the most requested are "
            "{top_skills}.",
            values,
            named,
            {i for c in top for i in c.ids},
            covers=(named, n),
            what=("skill-covered posting", "skill-covered postings"),
            pool="relevant",
        )
    else:
        add(
            "skills",
            "Skills",
            "None of the {evidence} relevant postings name a skill in the part of the ad Adzuna shows.",
            {"evidence": evidence},
            0,
            [],
            what=("skill-covered posting", "skill-covered postings"),
        )

    known = {k: v for k, v in market.seniority_mix.items() if k != "unknown"}
    if known:
        stated = sum(known.values())
        values = {
            "levels_stated": number(stated),
            "same_job": number(market.same_job),
            "level_mix": ", ".join(
                f"{v} {k}" for k, v in sorted(known.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }
        add(
            "seniority",
            "Seniority",
            "Where the level is stated ({levels_stated} of the {same_job} postings for this job, at any "
            "level): {level_mix}.",
            values,
            stated,
            {i for level in known for i in market.level_ids.get(level, [])},
            covers=(stated, market.same_job),
            what=("posting stating a level", "postings stating a level"),
            pool="for this job at any level",
        )

    if market.titles:
        values = {"common_titles": counts(market.titles[:3])}
        add(
            "titles",
            "Job titles in use",
            "The most common titles are {common_titles}.",
            values,
            n,
            {i for c in market.titles[:3] for i in c.ids},
            what=relevant,
        )

    modes = {k: v for k, v in market.work_mode_mix.items() if k != "unknown"}
    if sum(modes.values()) >= 3:  # usually unstated (2 of 63 in Bangalore): then it is a run note
        stated = sum(modes.values())
        values = {
            "modes_stated": number(stated),
            "evidence": evidence,
            "mode_mix": ", ".join(
                f"{v} {k}" for k, v in sorted(modes.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }
        add(
            "work_mode",
            "Work mode",
            "Work mode is stated in {modes_stated} of the {evidence} postings: {mode_mix}.",
            values,
            stated,
            {i for mode in modes for i in market.work_mode_ids.get(mode, [])},
            covers=(stated, n),
            what=("posting stating a work mode", "postings stating a work mode"),
            pool="relevant",
        )
    return facts


# --- Recommendations ------------------------------------------------------------------------
LEVEL_WORDS = {"entry": "Junior", "senior": "Senior", "lead": "Lead"}
MAX_TITLE_OPTIONS = 5
LEAD_SKILLS = 5


def title_options(request: HiringRequest, market: MarketStats) -> list[str]:
    """The requested role (with its level), then titles used by at least 2 evidence postings."""
    word = LEVEL_WORDS.get(request.seniority)
    options = [f"{word} {request.role}" if word else request.role]
    for title in market.titles:
        if title.postings >= 2 and fold(title.name) not in {fold(o) for o in options}:
            options.append(title.name)
    return options[:MAX_TITLE_OPTIONS]


def employers_naming(count: Count) -> int:
    return count.employers if count.employers is not None else count.postings  # saved before D84


def lead_skills(market: MarketStats) -> tuple[list[Count], str]:
    """Skills named by at least 2 different employers (one employer's boilerplate, repeated across
    its ads, counts once: D84), and how far to trust them (D65: evidence only)."""
    named, n = market.skills_named_in, market.evidence
    lead = [c for c in market.skills if c.postings >= 2 and employers_naming(c) >= 2][:LEAD_SKILLS]
    one_employer = [c.name for c in market.skills if c.postings >= 2 and employers_naming(c) < 2]
    dropped = f"; left out, named by one employer only: {', '.join(one_employer)}" if one_employer else ""
    if not named:
        return [], "no posting names a skill in the part of the ad Adzuna shows, so there is no list"
    if not lead:
        some = f"{named} of the {n} relevant postings name any"
        return [], f"no skill is named by two or more employers ({some}){dropped}"
    level, _ = confidence(named, covers=(named, n))
    if level == "low":
        return lead, f"directional: only {named} of the {n} relevant postings name a skill{dropped}"
    return lead, f"named in {named} of the {n} relevant postings ({level} confidence){dropped}"


# --- The frame ------------------------------------------------------------------------------
def evidence_status(market: MarketStats, policy: RunPolicy) -> EvidenceStatus:
    if market.evidence == 0:
        return "none"
    return "thin" if market.evidence < policy.min_relevant_postings else "sufficient"


def _searches(attempts: Sequence[SearchAttempt]) -> str:
    if not attempts:
        return "no search completed"
    return "; ".join(
        f"{a.where} ({a.scope}), last {a.max_days_old} days: {a.relevant_after} matching titles"
        for a in attempts
    )


_SAVED_ON = re.compile(r"\((\d{4}-\d{2}-\d{2})\)")


def banner(
    status: EvidenceStatus,
    market: MarketStats,
    policy: RunPolicy,
    attempts: Sequence[SearchAttempt],
    local: MarketStats | None = None,
    place: str = "",
    search_problem: str | None = None,
) -> str | None:
    """Python's warning at the top of the brief (D61, D79, D82, D91), never left to the LLM: why
    evidence is missing (the job search failed, no recordings offline), an offline replay, thin
    evidence, postings the LLM could not read, and a search that looked beyond the requested place."""
    searches = f"{len(attempts)} search{'' if len(attempts) == 1 else 'es'} ({_searches(attempts)})"
    no_recordings = any("(none found)" in a.source for a in attempts)
    offline = offline_source(attempts)
    saved = _SAVED_ON.search(offline or "")
    newest = f" (the newest saved on {saved.group(1)})" if saved else ""
    notes = []
    if status == "none":
        if search_problem:
            return (
                f"The job search failed before finding any postings: {search_problem}. This brief has no "
                "market evidence; that does not mean there are no such jobs."
            )
        if no_recordings:
            return (
                "Offline mode has no recorded postings to search, so this brief has no market evidence. "
                "Run a live search first (JOBS_SOURCE=adzuna)."
            )
        if offline:
            return (
                f"No saved ads match this job after {searches}. Offline mode replays only the ads saved "
                "during earlier live searches, so this says nothing about the market: run it live."
            )
        return f"No postings for this job were found after {searches}. This brief has no market evidence."
    if offline:
        notes.append(
            f"Offline replay: every figure comes from ads saved during earlier live searches{newest}, not "
            "from Adzuna today, so counts describe the saved ads, not the market. Run it live for the "
            "real market."
        )
    if search_problem:
        notes.append(
            f"The job search stopped early: {search_problem}. The figures cover only the postings "
            "fetched before that."
        )
    first = attempts[0].queries[0] if attempts and attempts[0].queries else None
    if first is not None and first.total_matches and first.total_matches > first.fetched:
        pages = ", ".join(map(str, first.pages))
        notes.append(
            f"Sampled: we read {first.fetched} of the {number(first.total_matches)} "
            + ("saved ads" if offline else "ads Adzuna lists")
            + f" for {first.title} in {attempts[0].where} (pages {pages} of the newest-first list). Counts "
            "such as postings and employers are of this sample, not of the whole market"
            + (
                (
                    "; the share of recent ads is counted in the saved ads."
                    if offline
                    else "; the share of recent ads is Adzuna's own count."
                )
                if first.recent_matches is not None
                else "."
            )
        )
    if status == "thin":
        notes.append(
            f"Insufficient evidence: only {market.evidence} postings are this job (confident findings need "
            f"{policy.min_relevant_postings}) after {searches}. Treat every finding as directional."
        )
    if market.distinct and market.not_read / market.distinct >= UNREAD_FROM:
        notes.append(
            f"{market.not_read} of the {market.distinct} postings could not be read by the LLM, so every "
            "finding is one confidence level lower."
        )
    if local is not None:
        wider = ", ".join(
            dict.fromkeys(a.where for a in attempts[1:] if place_head(a.where) != place_head(place))
        )
        notes.append(
            f"The search widened beyond {place} (to {wider}): {local.evidence} of the {market.evidence} "
            f"postings for this job are in {place} itself. Figures cover the wider area unless they say "
            f"otherwise; the hiring outlook is judged on {place} alone."
        )
    return " ".join(notes) or None


def summary_template(status: EvidenceStatus, facts: Sequence[Fact], widened: bool) -> str:
    """Python's own 2-3 sentence summary (the template brief), with placeholders only."""
    if status == "none":
        return (
            "No {role} postings were found in {place} for the period searched. The run notes list each "
            "search, so the request can be adjusted."
        )
    where = "in and around {place}" if widened else "in {place}"
    text = (
        "{evidence} of the {read} postings read are relevant {role} postings " + where + ", from "
        "{employers} employers; the brief's rule rates the hiring outlook {outlook}. "
    )
    if any(f.id == "pay" and "pay_low" in f.values for f in facts):
        text += (
            "Where pay is disclosed ({salary_covered} of them), it runs from {pay_low} to {pay_high} a year; "
            "{skill_covered} name a skill."
        )
    else:
        text += "Too few of them disclose pay for a salary band ({salary_covered} do); "
        text += "{skill_covered} name a skill."
    return text


def frame_brief(
    request: HiringRequest,
    policy: RunPolicy,
    market: MarketStats,
    local: MarketStats | None,
    attempts: Sequence[SearchAttempt],
    search_problem: str | None = None,
) -> BriefFrame:
    """Everything Python decides before the LLM writes. `local`: the requested place alone,
    when the search widened the place (the outlook is judged there, D60). `search_problem`: why
    the job search stopped, when an API error stopped it (D82)."""
    unread_share = market.not_read / market.distinct if market.distinct else 0.0
    facts = build_facts(request, policy, market, local, attempts, unread_share=unread_share)
    first = attempts[0].queries[0] if attempts and attempts[0].queries else None
    sampled = bool(first and first.total_matches and first.total_matches > first.fetched)
    outlook = hiring_outlook(
        request,
        local or market,
        request.location,
        unread_share=unread_share,
        sample=(first.fetched, first.total_matches) if sampled else None,
    )
    general = {
        "role": request.role,
        "place": request.location,
        "country": request.market.name,
        "outlook": outlook.label,
    }
    # One placeholder, one value: the summary may use any of them, so a clash would be a bug.
    seen = dict(general)
    for values in [f.values for f in facts] + [outlook.values]:
        for key, value in values.items():
            if seen.setdefault(key, value) != value:
                raise ValueError(f"placeholder {{{key}}} has two values: {seen[key]!r} and {value!r}")
    status = evidence_status(market, policy)
    skills, skills_note = lead_skills(market)
    return BriefFrame(
        evidence_status=status,
        banner=banner(status, market, policy, attempts, local, request.location, search_problem),
        facts=facts,
        outlook=outlook,
        general=general,
        title_options=title_options(request, market),
        lead_skills=skills,
        skills_note=skills_note,
        summary=summary_template(status, facts, local is not None),
        currency_note=currency_note(request, market),
        converted_pay=converted_pay(request, market),
        sampled=sampled,
        offline=offline_source(attempts) is not None,
    )


def converted_pay(request: HiringRequest, market: MarketStats) -> ConvertedPay | None:
    """The pay band in the user's currency when it is not the employers' (D92, replacing D85's
    no-conversion rule at the user's request): the band only, at fixed dated reference rates."""
    band = market.salary
    if band is None or request.currency == band.currency:
        return None
    figures = [convert(v, band.currency, request.currency) for v in (band.low, band.median, band.high)]
    if any(f is None for f in figures):
        return None  # no reference rate: currency_note says the band is not converted
    low, median, high = figures
    return ConvertedPay(
        currency=request.currency,
        low=low,
        median=median,
        high=high,
        rate=rate_text(band.currency, request.currency),
        rates_date=RATES_DATE,
    )


def currency_note(request: HiringRequest, market: MarketStats | None = None) -> str | None:
    """The user's currency is not the market's: salaries stay as the employers wrote them, and the
    band is also shown converted (D92). Never a silent conversion."""
    shown = request.market.currency
    if request.currency == shown:
        return None
    written = f"Salaries are in {shown}, as the employers in {request.market.name} wrote them."
    if convert(1.0, shown, request.currency) is None:
        return f"{written} There is no reference rate for {request.currency}, so nothing is converted."
    if market is None or market.salary is None:
        return f"{written} There is no salary band to show in {request.currency}."
    return (
        f"{written} The salary band is also shown in {request.currency}, at {RATES_SOURCE} of "
        f"{RATES_DATE} ({rate_text(shown, request.currency)}); single salaries are not converted."
    )
