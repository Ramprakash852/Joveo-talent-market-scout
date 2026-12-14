"""The search_jobs tool: the only tool the agent's LLM can call.

The planner LLM is bound to this tool, and its tool call IS the search plan
(D18). The tool's arguments are exactly what the model decides: which job
titles to search, and where. Python validates that call before anything
runs, and the fetch_postings ToolNode then executes exactly the validated call.

Everything the model must not choose is read from the run instead, through
ToolRuntime (injected by LangGraph, never shown to the model, verified):
the job source (live API or offline recordings) from the run context, and the
country, scope, date window and target from the validated request and plan
in state.

Job-API failures are data, not exceptions: run_search records them in the
result and collect_postings decides what they mean (e.g. stop broadening after
a quota error). Only bugs raise, and those stop the run where it can be resumed.
"""

from __future__ import annotations

import math
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.types import Command

from scout.analysis.market import PACE_WINDOW_DAYS, RECENT_DAYS
from scout.errors import ConfigError, JobSourceError
from scout.models import HiringRequest, JobQuery, Posting, QueryResult, RunPolicy, SearchPlan
from scout.sources.base import PAGE_SIZE, JobSource, SourceQuery
from scout.state import ScoutContext  # typed runtime: no pydantic warning, same context object (verified)

SEARCH_TOOL = "search_jobs"
# Adzuna documents no limit on how deep paging goes, and we have not tested deep pages.
# Many search backends cap it, so the spread stays inside the newest 1,000 results.
MAX_PAGE = 20


def pages_to_fetch(total_matches: int, wanted: int) -> list[int]:
    """Which pages to request after page 1, for a search with `total_matches` results.

    Enough pages to reach `wanted` postings. When the search has more pages than that,
    they are spread evenly across the newest-first list: the newest 150 ads of a big
    market are often one employer's bulk posting from a single day (measured: 19 of the
    newest 50 "Engineer, Texas" ads were from one company). The spread uses only full
    pages (the last page is usually partial, so it would buy fewer postings for the same
    call) and never goes past MAX_PAGE.
    """
    total_pages = min(math.ceil(total_matches / PAGE_SIZE), MAX_PAGE)
    needed = min(total_pages, math.ceil(max(wanted, 0) / PAGE_SIZE))
    if needed <= 1:
        return []
    if total_pages <= needed:
        return list(range(2, total_pages + 1))
    # More pages than needed means more than `needed` full pages, so this never runs short.
    full_pages = min(total_matches // PAGE_SIZE, MAX_PAGE)
    step = (full_pages - 1) / (needed - 1)
    return [1 + math.floor(i * step + 0.5) for i in range(1, needed)]  # round half up, ascending


def max_postings_per_run(policy: RunPolicy) -> int:
    """The most postings one run can collect: every search is capped in calls (D60), and each
    call returns at most one page. With the defaults (3 + 2 + 2 calls) that is 350 postings,
    i.e. at most 18 LLM batches of 20 (D68)."""
    calls = policy.first_search_max_calls + policy.max_broaden_attempts * policy.broaden_max_calls
    return calls * PAGE_SIZE


def pages_after(start: int, total_matches: int, wanted: int) -> list[int]:
    """Pages after a start page other than 1 (the window step): the next ones in order,
    enough for `wanted` more postings, never past the last page or MAX_PAGE."""
    last = min(math.ceil(total_matches / PAGE_SIZE), MAX_PAGE)
    extra = math.ceil(max(wanted, 0) / PAGE_SIZE)
    return list(range(start + 1, min(last, start + extra) + 1))


def run_search(
    source: JobSource,
    country: str,
    queries: list[JobQuery],
    where: str,
    plan: SearchPlan,
    run_id: str | None = None,
    count_recent: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Run each title query until the plan's target is reached. Returns (summary, artifact).

    count_recent: when the first title has more matches than were fetched (the market is
    sampled), ask Adzuna for its count over the last 7 days too: one call, its postings unused,
    outside the page cap but inside the run's budget (D88).

    The first query always runs; later ones only while the target is not yet reached.
    Every search stops at its call cap (plan.max_calls, D60): a normal limit, not an error.
    A title may start at a later page (plan.first_pages: the window step skips the newest
    pages, which the shorter window already returned). A fatal error (bad key, quota, an
    outage that survived a retry) stops the remaining queries; a rejected query skips only
    itself. Postings found by more than
    one query (or on two overlapping pages) are kept once (by id).
    """
    found: dict[str, Posting] = {}
    results: list[QueryResult] = []
    errors: list[str] = []
    fatal = False
    calls = 0

    def at_cap() -> bool:
        return plan.max_calls is not None and calls >= plan.max_calls

    for index, query in enumerate(queries):
        remaining = plan.target_postings - len(found)
        reason = None
        if fatal:
            reason = "stopped after an earlier error"
        elif index > 0 and remaining <= 0:
            reason = "target already reached"
        elif at_cap():
            reason = "call limit for this search reached"
        if reason:
            results.append(QueryResult(title=query.title, match=query.match, skipped=reason))
            continue
        got: list[Posting] = []
        pages: list[int] = []
        total: int | None = None
        error: str | None = None
        start = plan.first_pages.get(query.title.casefold(), 1)
        try:
            calls += 1
            first = source.search(_query(country, query, where, plan, page=start, run_id=run_id))
            got, pages, total = list(first.postings), [start], first.total_matches
            following = (
                pages_to_fetch(total, remaining)
                if start == 1
                else pages_after(start, total, remaining - len(first.postings))
            )
            for page in following:
                if at_cap():
                    break
                calls += 1
                got += source.search(_query(country, query, where, plan, page=page, run_id=run_id)).postings
                pages.append(page)
        except JobSourceError as exc:  # keep what this query already returned
            errors.append(f"'{query.title}': {exc}")
            fatal, error = exc.fatal, str(exc)
        recent = None
        sampled = total is not None and total > len(got)
        if count_recent and index == 0 and not error and sampled and plan.max_days_old > RECENT_DAYS:
            recent_plan = plan.model_copy(update={"max_days_old": RECENT_DAYS})
            try:
                recent = source.search(_query(country, query, where, recent_plan, page=1, run_id=run_id))
                recent = recent.total_matches
            except JobSourceError as exc:  # pace falls back to the sample; the brief says so
                errors.append(f"'{query.title}' (count of the last {RECENT_DAYS} days): {exc}")
                fatal, recent = exc.fatal, None
        before = len(found)
        for posting in got:  # date-sorted pages can overlap when a new ad arrives between calls
            found.setdefault(posting.id, posting)
        new = len(found) - before
        results.append(
            QueryResult(
                title=query.title,
                match=query.match,
                total_matches=total,
                fetched=len(got),
                new=new,
                pages=pages,
                error=error,
                recent_matches=recent,
            )
        )

    summary = "; ".join(_describe(r) for r in results) or "no queries"
    artifact = {
        "source": source.name,
        "postings": [p.model_dump(mode="json") for p in found.values()],
        "queries": [r.model_dump() for r in results],
        "errors": errors,
        "fatal": fatal,
    }
    return f"{len(found)} postings from {source.name}: {summary}", artifact


def _query(
    country: str, query: JobQuery, where: str, plan: SearchPlan, page: int, run_id: str | None
) -> SourceQuery:
    return SourceQuery(
        country=country,
        title=query.title,
        match=query.match,
        where=where,
        scope=plan.scope,
        max_days_old=plan.max_days_old,
        page=page,
        run_id=run_id,
    )


def _describe(result: QueryResult) -> str:
    if result.skipped:
        return f"'{result.title}' skipped ({result.skipped})"
    if result.error:
        return f"'{result.title}' failed ({result.error})"
    return f"'{result.title}' {result.fetched} of {result.total_matches} matches"


@tool(SEARCH_TOOL, response_format="content_and_artifact", parse_docstring=True)
def search_jobs(queries: list[JobQuery], where: str, runtime: ToolRuntime[ScoutContext]) -> tuple[str, dict]:
    """Search recent job postings in one place, once per job title.

    Args:
        queries: Different job titles for the same job, the requested title first.
        where: Place name to search, e.g. "Bangalore", "Austin" or "Texas".
        runtime: Injected by LangGraph; not chosen by the model.
    """
    source = runtime.context.job_source
    if source is None:
        raise ConfigError("No job source configured for this run.")
    request = HiringRequest.model_validate(runtime.state["request"])  # a dict after a checkpoint reload
    plan = SearchPlan.model_validate(runtime.state["search_plan"])
    run_id = (runtime.config or {}).get("configurable", {}).get("thread_id")  # budget and replay per run
    first_search = not runtime.state.get("search_attempts")
    return run_search(
        source,
        request.country_code,
        [JobQuery.model_validate(q) for q in queries],
        where,
        plan,
        run_id=str(run_id) if run_id else None,
        count_recent=first_search and plan.max_days_old == PACE_WINDOW_DAYS,  # the outlook's 30-day base
    )


def _skip_answered(request: Any, execute: Any) -> Any:
    """Run a tool call only once. A ToolNode re-runs the latest planned call every time the
    graph enters it (verified), which in the broaden loop would repeat paid API calls."""
    answered = {m.tool_call_id for m in request.state.get("messages", []) if isinstance(m, ToolMessage)}
    if request.tool_call["id"] in answered:
        return Command(update={})
    return execute(request)


def search_tool_node() -> ToolNode:
    """The fetch_postings node. handle_tool_errors=False: the arguments are written by our own
    code, so a failure there is a bug to stop on, not a message for a model to read (D47)."""
    return ToolNode([search_jobs], handle_tool_errors=False, wrap_tool_call=_skip_answered)
