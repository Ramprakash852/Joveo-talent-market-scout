"""The broadening ladder (D60): what "search again" means, in pure functions.

Shared by the router (`can_widen`: is anything left to widen?) and the broaden_search node
(`next_search`: the wider plan), so the two can never disagree: the router never sends the
run into a broaden that has nothing to do.

Each broaden takes the next step that applies; changes accumulate:
1. Look further back: the window grows to policy.broaden_days_old (60 days), same place.
   It keeps the job and the place exact (measured: 63 -> 88 matches for 'Data Analyst,
   Bangalore'); the cost is older ads, which the brief can see in each posting's date.
2. Widen the place: a city becomes its region, read from the postings already found
   (Adzuna's area path: Austin -> Texas), or the whole country when the region is unknown
   or is the city itself; a region becomes the whole country.

No LLM and no keyword searches. Window and place are Python's decisions (D40), the titles
were approved by the user, and keyword search measured zero gain: every keyword result
whose title matched had already been found by the title search (D11 amended).
Titles: the requested role always; another title unless its last search found nothing or was
rejected. Each broadened search may spend at most policy.broaden_max_calls calls, and the
window step starts each title after the pages the shorter window already returned.
"""

from __future__ import annotations

from collections.abc import Sequence

from scout.analysis.postings import same_place
from scout.analysis.screening import region_of
from scout.models import HiringRequest, JobQuery, Posting, QueryResult, RunPolicy, SearchAttempt, SearchPlan
from scout.sources.base import PAGE_SIZE


def can_widen(plan: SearchPlan, policy: RunPolicy) -> bool:
    """True while a step of the ladder is left: the window, or a wider place."""
    return plan.max_days_old < policy.broaden_days_old or plan.scope != "country"


def _last_results(attempts: Sequence[SearchAttempt], *, where: str | None = None) -> dict[str, QueryResult]:
    """Each title's latest search result (optionally only searches of one place)."""
    last: dict[str, QueryResult] = {}
    for attempt in attempts:  # oldest first, so the latest result of each title wins
        if where is None or attempt.where == where:
            for result in attempt.queries:
                last[result.title.casefold()] = result
    return last


def titles_to_repeat(
    plan: SearchPlan, attempts: Sequence[SearchAttempt]
) -> tuple[list[JobQuery], dict[str, str]]:
    """(queries to search again, {dropped title: why}). The requested role (always first, D41)
    is kept; another title is dropped when its last search ran and found nothing, or was
    rejected by the job API; a title that never ran (target or call limit reached) is kept.
    Measured: 'MIS Analyst' found 0 in Bangalore, so a wider search should not pay for it."""
    last = _last_results(attempts)
    kept, dropped = [plan.queries[0]], {}
    for query in plan.queries[1:]:
        result = last.get(query.title.casefold())
        if result is not None and result.error:
            dropped[query.title] = "rejected by the job API"
        elif result is not None and not result.skipped and not result.total_matches:
            dropped[query.title] = "found nothing"
        else:
            kept.append(query)
    return kept, dropped


def window_start_pages(
    plan: SearchPlan, queries: Sequence[JobQuery], attempts: Sequence[SearchAttempt]
) -> dict:
    """Where each title starts when only the window grows. Results are newest first, so the
    longer window's first `previous total` results are the ads the shorter window returned:
    start at the page holding result number previous total + 1 (measured: the 60-day page 1
    for 'Data Analyst, Bangalore' was the same 50 ads as the 30-day page 1)."""
    last = _last_results(attempts, where=plan.where)
    starts = {}
    for query in queries:
        result = last.get(query.title.casefold())
        page = (result.total_matches // PAGE_SIZE) + 1 if result is not None and result.total_matches else 1
        if page > 1:
            starts[query.title.casefold()] = page
    return starts


WIDEN_NOTE = "postings matched the job titles (need "  # in every broadening note (next_search)


def is_widen_note(text: str) -> bool:
    """True for the note a wider search leaves in the run's assumptions: a search decision."""
    return text.startswith("Only ") and WIDEN_NOTE in text


def next_search(
    plan: SearchPlan,
    request: HiringRequest,
    attempts: Sequence[SearchAttempt],
    postings: Sequence[Posting],
    policy: RunPolicy,
    *,
    relevant: int,
) -> tuple[SearchPlan, str] | None:
    """The next, wider search and the note explaining it; None when nothing is left to widen."""
    queries, dropped = titles_to_repeat(plan, attempts)
    country = {"where": request.market.name, "scope": "country", "first_pages": {}}
    if plan.max_days_old < policy.broaden_days_old:
        changes: dict = {
            "max_days_old": policy.broaden_days_old,
            "first_pages": window_start_pages(plan, queries, attempts),
        }
        action = f"searched the last {policy.broaden_days_old} days"
    elif plan.scope == "city":
        region = region_of(postings)
        if region and not same_place(region, plan.where):
            changes = {"where": region, "scope": "region", "first_pages": {}}
            action = f"widened the area from {plan.where} to {region} (the region of the postings found)"
        else:
            changes = country
            why = "its region is not known" if not region else f"its region has the same name, {region}"
            action = f"searched all of {request.market.name} ({why})"
    elif plan.scope == "region":
        changes = country
        action = f"widened the area from {plan.where} to all of {request.market.name}"
    else:
        return None
    wider = plan.model_copy(update={**changes, "queries": queries, "max_calls": policy.broaden_max_calls})
    note = f"Only {relevant} {WIDEN_NOTE}{policy.min_relevant_postings}): {action}"
    if dropped:
        reasons = ", ".join(f"{title!r} ({why})" for title, why in dropped.items())
        note += f"; no longer searching {reasons}"
    return wider, note
