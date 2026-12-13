"""Search nodes: plan, review, fetch, collect, broaden.

plan_search  The planner LLM is bound to the search_jobs tool; its tool call IS the plan
             (D18). The call's arguments are checked inside the LLM chain (a malformed call
             gets one repair round), then Python applies the guardrails below and writes a
             clean tool call into state: the call a ToolNode will execute in Phase 7.
review_plan  Optional pause (skipped with --yes): the user approves or edits the plan.
             interrupt() plus a pure merge of the edits, so re-running it on resume is safe.

fetch_postings  Not a function here: a ToolNode that runs the approved search_jobs call (tools.py).
collect_postings  Reads that call's result, merges postings, marks reposts (D58), counts the
                  postings matching an approved title (D59) and records the attempt.
broaden_search  Pure (no LLM, no I/O): the next step of the broadening ladder (D60,
                broadening.py) as a new planned call, which the ToolNode then runs once.
"""

from __future__ import annotations

import logging
import re

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from scout.analysis.postings import levels as _levels
from scout.analysis.postings import same_place
from scout.analysis.postings import words as _words
from scout.analysis.screening import mark_reposts, matches_search
from scout.broadening import next_search
from scout.errors import ConfigError, LLMOutputError
from scout.models import (
    Funnel,
    HiringRequest,
    JobQuery,
    PlanReview,
    Posting,
    QueryResult,
    RunPolicy,
    SearchAttempt,
    SearchCall,
    SearchPlan,
)
from scout.prompts import plan_messages
from scout.state import ScoutContext, ScoutState
from scout.tools import SEARCH_TOOL, search_jobs

log = logging.getLogger(__name__)

MAX_TITLE_CHARS = 80


class PlanError(ValueError):
    """The planner's answer contained no usable search_jobs call."""


# --- Pure helpers (unit-tested without a graph) -----------------------------------------
def _clean(title: str) -> str:
    """Normalise spaces; '' (= drop) for titles with no letter or too long to be a title."""
    title = re.sub(r"\s+", " ", title).strip()
    if not re.search(r"[^\W\d_]", title) or len(title) > MAX_TITLE_CHARS:
        return ""
    return title


def check_plan_call(message: AIMessage) -> None:
    """Used inside the LLM chain: a malformed call raises, which gives the model a repair round."""
    calls = [call for call in message.tool_calls if call["name"] == SEARCH_TOOL]
    if not calls:
        raise PlanError(f"call the {SEARCH_TOOL} tool")
    for call in calls:
        SearchCall.model_validate(call["args"])


def fallback_plan(request: HiringRequest, policy: RunPolicy) -> SearchPlan:
    """The plan we run when the planner gives nothing usable: the role title, where asked."""
    return SearchPlan(
        queries=[JobQuery(title=request.role, match="title")],
        where=request.location,
        scope=request.location_scope,
        max_days_old=policy.max_days_old,
        target_postings=policy.target_postings,
    )


def validate_plan(
    proposed: list[dict], request: HiringRequest, policy: RunPolicy
) -> tuple[SearchPlan, list[str]]:
    """Turn the planner's tool call(s) into a plan we are willing to run, and say what changed.

    The model chooses the title variants and the place name; these rules are Python's:
    - the requested role is always the first query, and every first-search query matches on
      the title (keyword matching returned ~30% on-topic ads, measured);
    - a variant that adds a seniority level the role does not have is dropped (a different
      labour market), and so is a variant broader than the role ("Analyst" for "Data Analyst");
    - a variant containing all the words of an earlier title is dropped: titles match when
      all their words appear in any order, so it would only return a subset (a wasted call);
    - titles about the work mode ("remote") or that are not usable titles are dropped;
    - at most policy.max_queries queries (each costs job-API calls);
    - the place is accepted only when it is the requested place, written more precisely;
    - scope, date window and target come from the request and the policy.
    Raises PlanError if no call is usable.
    """
    calls: list[SearchCall] = []
    for args in proposed:  # Gemini may split one plan into several parallel calls
        try:
            calls.append(SearchCall.model_validate(args))
        except ValidationError:
            continue
    if not calls:
        raise PlanError("the planner made no usable search_jobs call")

    notes: list[str] = []
    role = JobQuery(title=request.role, match="title")
    role_words, role_levels = _words(request.role), _levels(request.role)
    kept: list[JobQuery] = [role]
    other_level, broader, covered, not_titles = [], [], [], []
    for query in (q for call in calls for q in call.queries):
        title = _clean(query.title)
        if not title or "remote" in _words(title):
            not_titles.append(query.title)
            continue
        words = _words(title)
        if any(words == _words(k.title) for k in kept):
            continue  # the same title, in another case or order
        if _levels(title) - role_levels:  # adds a level the role does not have
            other_level.append(title)
            continue
        if words < role_words:  # fewer words: a broader search that mixes in other jobs/levels
            broader.append(title)
            continue
        cover = next((k.title for k in kept if _words(k.title) <= words), None)
        if cover:
            covered.append(f"{title} (already covered by '{cover}')")
            continue
        kept.append(JobQuery(title=title, match="title"))
    if other_level:
        notes.append(f"Left out titles for another seniority level: {', '.join(other_level)}")
    if broader:
        notes.append(f"Left out titles broader than the requested role: {', '.join(broader)}")
    if covered:
        notes.append(f"Left out titles that would only repeat results: {', '.join(covered)}")
    if not_titles:
        notes.append(f"Left out entries that are not job titles: {', '.join(not_titles)}")
    if not any(_words(q.title) == _words(request.role) for c in calls for q in c.queries):
        notes.append(f"Added the requested role '{request.role}' as the first search")
    if len(kept) > policy.max_queries:
        over = [q.title for q in kept[policy.max_queries :]]
        notes.append(f"Left out titles over the limit of {policy.max_queries}: {', '.join(over)}")
        kept = kept[: policy.max_queries]

    where = next((c.where.strip() for c in calls if c.where.strip()), "")
    if not same_place(where, request.location):
        if where:
            notes.append(f"Searching '{request.location}' as requested (the planner suggested '{where}')")
        where = request.location
    plan = SearchPlan(
        queries=kept,
        where=where,
        scope=request.location_scope,
        max_days_old=policy.max_days_old,
        target_postings=policy.target_postings,
    )
    return plan, notes


def apply_review(plan: SearchPlan, review: PlanReview, policy: RunPolicy) -> tuple[SearchPlan, list[str]]:
    """Merge the user's edits into the plan. The user is in charge: no anchoring, only cleaning."""
    changes: dict[str, object] = {}
    notes: list[str] = []
    if review.titles is not None:
        titles = list(dict.fromkeys(t for t in (_clean(t) for t in review.titles) if t))
        if len(titles) > policy.max_queries:
            notes.append(f"only the first {policy.max_queries} titles kept")
            titles = titles[: policy.max_queries]
        if titles and titles != plan.titles():
            match = {q.title.casefold(): q.match for q in plan.queries}  # a retyped title keeps its match
            changes["queries"] = [JobQuery(title=t, match=match.get(t.casefold(), "title")) for t in titles]
            notes.insert(0, f"titles: {', '.join(titles)}")
    if review.where and review.where != plan.where:
        changes["where"] = review.where
        notes.append(f"place: {review.where}")
    if review.scope and review.scope != plan.scope:
        changes["scope"] = review.scope
        notes.append(f"scope: {review.scope}")
    if review.max_days_old and review.max_days_old != plan.max_days_old:
        changes["max_days_old"] = review.max_days_old
        notes.append(f"window: last {review.max_days_old} days")
    if not changes:
        return plan, ["Search plan reviewed and approved by the user"]
    return plan.model_copy(update=changes), [f"Search plan edited by the user ({'; '.join(notes)})"]


def plan_message(plan: SearchPlan, *, attempt: int) -> AIMessage:
    """The tool call a ToolNode will execute, built by Python from the validated plan.

    One id per search attempt (0 for the first search, then the broaden count): a review edit
    REPLACES the attempt's call (add_messages replaces by id, verified), while a broadened
    search must use a new attempt number so earlier calls and their results stay as they were.
    """
    message_id = f"search-plan-{attempt}"
    call = {"name": SEARCH_TOOL, "args": plan.call(), "id": f"{message_id}-call", "type": "tool_call"}
    return AIMessage(content="", id=message_id, tool_calls=[call])


# --- Nodes ------------------------------------------------------------------------------
def plan_search(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Ask the planner to call search_jobs, then apply the guardrails."""
    llms = runtime.context.llms
    if llms is None:
        raise ConfigError("No LLM configured for this run.")
    request: HiringRequest = state["request"]
    policy = state.get("policy") or RunPolicy()
    notes: list[str] = []
    try:
        message = llms.plan.invoke_tools(plan_messages(request, policy), [search_jobs], check=check_plan_call)
        plan, notes = validate_plan(
            [call["args"] for call in message.tool_calls if call["name"] == SEARCH_TOOL], request, policy
        )
    except (LLMOutputError, PlanError) as exc:  # answered, but never with a usable plan
        log.warning("planning fell back to the role title: %s", exc)
        plan = fallback_plan(request, policy)
        notes = ["The planner gave no usable search plan, so the search uses the role title only"]
    # LLMUnavailableError is not caught: the run stops before this node and `scout resume` retries it.
    # Window, place and titles are not repeated in the notes: the brief reads them from search_plan.
    plan = plan.model_copy(update={"max_calls": policy.first_search_max_calls})  # leaves calls for broadening
    return {
        "search_plan": plan,
        "messages": [plan_message(plan, attempt=state.get("broaden_count", 0))],
        "assumptions": notes,
    }


def review_plan(state: ScoutState) -> dict:
    """Pause so the user can approve or edit the plan. interrupt() plus a pure merge."""
    plan: SearchPlan = state["search_plan"]
    policy = state.get("policy") or RunPolicy()
    review = interrupt(
        {"kind": "plan_review", "plan": plan.model_dump(), "max_titles": policy.max_queries},
        response_schema=PlanReview,
    )
    edited, notes = apply_review(plan, review, policy)
    if edited is plan:
        return {"assumptions": notes}
    message = plan_message(edited, attempt=state.get("broaden_count", 0))  # same attempt: replaces
    return {"search_plan": edited, "messages": [message], "assumptions": notes}


def search_result(state: ScoutState, attempt: int) -> ToolMessage | None:
    """The result of this attempt's planned call (ids follow plan_message: search-plan-<n>-call)."""
    call_id = f"search-plan-{attempt}-call"
    return next(
        (
            m
            for m in reversed(state.get("messages", []))
            if isinstance(m, ToolMessage) and m.tool_call_id == call_id
        ),
        None,
    )


def approved_titles(state: ScoutState) -> list[str]:
    """Every title the run has searched or plans to search (they were approved at review)."""
    titles = [
        q.title for a in state.get("search_attempts", []) for q in SearchAttempt.model_validate(a).queries
    ]
    titles += SearchPlan.model_validate(state["search_plan"]).titles()
    return list(dict.fromkeys(titles))


def collect_postings(state: ScoutState) -> dict:
    """Merge this attempt's postings into the run's (by id), mark reposts again over the whole
    collection (D58), count the postings that match an approved title (D59: the number the
    "enough postings?" decision reads) and record what the search did."""
    attempt = state.get("broaden_count", 0)
    funnel = state.get("funnel") or Funnel()
    result = search_result(state, attempt)
    if result is None:  # nothing was searched in this attempt
        return {"funnel": funnel}
    artifact = result.artifact or {}
    new = [Posting.model_validate(p) for p in artifact.get("postings", [])]  # dicts after a reload
    known = {p.id: p for p in (Posting.model_validate(p) for p in state.get("postings", []))}
    added = [p for p in new if p.id not in known]
    known.update({p.id: p for p in added})
    postings = mark_reposts(known.values())
    distinct = [p for p in postings if p.repost_of is None]
    request = HiringRequest.model_validate(state["request"])
    titles = approved_titles(state)
    counted = sum(matches_search(p, titles, request.seniority) for p in distinct)
    plan = SearchPlan.model_validate(state["search_plan"])
    queries = [QueryResult.model_validate(q) for q in artifact.get("queries", [])]
    record = SearchAttempt(
        attempt=attempt,
        source=artifact.get("source", "unknown"),
        where=plan.where,
        scope=plan.scope,
        max_days_old=plan.max_days_old,
        queries=queries,
        new_postings=len(added),
        relevant_after=counted,
    )
    update: dict = {
        "postings": postings,
        "funnel": funnel.model_copy(
            update={
                "fetched": funnel.fetched + sum(q.fetched for q in queries),  # before any de-duplication
                "unique": len(known),
                "reposts": len(postings) - len(distinct),
                "relevant_prescreen": counted,
            }
        ),
        "search_attempts": [record],
        "fetch_errors": artifact.get("errors", []),
    }
    if artifact.get("fatal"):
        update["api_fatal"] = True  # bad key or quota: the router stops broadening
    return update


def broaden_search(state: ScoutState) -> dict:
    """Search again, wider: the next step of the ladder (D60) as a new planned tool call.

    Pure (no LLM, no I/O), so re-running it on resume is safe. The new call gets the next
    attempt number, so the ToolNode runs it exactly once and earlier calls stay as they were.
    """
    funnel = state.get("funnel") or Funnel()
    step = next_search(
        SearchPlan.model_validate(state["search_plan"]),
        HiringRequest.model_validate(state["request"]),
        [SearchAttempt.model_validate(a) for a in state.get("search_attempts", [])],
        [Posting.model_validate(p) for p in state.get("postings", [])],
        state.get("policy") or RunPolicy(),
        relevant=funnel.relevant_prescreen,
    )
    if step is None:  # the router checks can_widen first, so reaching this is a bug
        raise RuntimeError("broaden_search ran with nothing left to widen")
    wider, note = step
    attempt = state.get("broaden_count", 0) + 1
    return {
        "broaden_count": attempt,
        "search_plan": wider,
        "messages": [plan_message(wider, attempt=attempt)],
        "assumptions": [note],
    }
