"""Routing: the pure functions behind every conditional edge.

They read state only (thresholds come from state["policy"]), never call an
LLM and never do I/O, so every routing decision is unit-tested on plain
dictionaries. The LLM may write a field such as `needs_clarification`, but
what happens next is decided here, in code that is visible in the graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langgraph.graph import END
from langgraph.types import Send

from scout.broadening import can_widen
from scout.models import BriefFrame, HiringRequest, Posting, RunPolicy, SearchPlan
from scout.state import ScoutState


def _policy(state: ScoutState) -> RunPolicy:
    return state.get("policy") or RunPolicy()


def route_after_assess(state: ScoutState) -> Literal["ask_user", "plan_search", "__end__"]:
    """Decision 1 from the assessment: is the request clear enough to search?"""
    if state.get("abort_reason"):
        return END  # e.g. a country Adzuna does not cover: stop with a clear message
    rounds_left = state.get("clarification_rounds", 0) < _policy(state).max_clarification_rounds
    if state.get("needs_clarification") and rounds_left:
        return "ask_user"
    if not state.get("request"):
        return END  # never search without a validated request (the CLI explains the stop)
    return "plan_search"


def route_after_plan(state: ScoutState) -> Literal["review_plan", "fetch_postings"]:
    """Show the search plan to the user unless they passed --yes."""
    return "fetch_postings" if state.get("auto_approve_plan") else "review_plan"


def should_broaden(state: ScoutState) -> bool:
    """Decision 2 from the assessment: too few relevant postings, and retries left?"""
    if state.get("api_fatal"):
        return False  # quota or auth failure: more searches would fail as well
    policy = _policy(state)
    funnel = state.get("funnel")
    relevant = funnel.relevant_prescreen if funnel else 0  # distinct postings matching a title (D59)
    plan = state.get("search_plan")
    return (
        relevant < policy.min_relevant_postings
        and state.get("broaden_count", 0) < policy.max_broaden_attempts
        and plan is not None
        and can_widen(SearchPlan.model_validate(plan), policy)  # the same rule broaden_search follows
    )


def make_batches(postings: Sequence[Posting | dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    """Split postings into batches in a stable order (sorted by id), as JSON-ready dicts.

    Dicts, not models: Send payloads are checkpointed, so plain JSON keeps them
    small, and the node sees the same shape on a fresh run and after a resume.
    """
    ordered = sorted((Posting.model_validate(p) for p in postings), key=lambda p: p.id)
    dumped = [p.model_dump(mode="json") for p in ordered]
    return [dumped[i : i + size] for i in range(0, len(dumped), size)]


def route_after_collect(state: ScoutState) -> str | list[Send]:
    """Broaden the search, or fan out one analyse_batch task per batch, or go straight to aggregate."""
    if should_broaden(state):
        return "broaden_search"
    distinct = [p for p in state.get("postings", []) if Posting.model_validate(p).repost_of is None]
    batches = make_batches(distinct, _policy(state).batch_size)  # reposts are never analysed (D58)
    if not batches:
        return "aggregate_market"  # zero postings: nothing to analyse, the brief explains why
    # A Send task sees only its payload, so it carries the request it is read against (as JSON).
    request = HiringRequest.model_validate(state["request"]).model_dump(mode="json")
    return [
        Send("analyse_batch", {"batch_id": i, "postings": batch, "request": request})
        for i, batch in enumerate(batches)
    ]


def route_after_frame(state: ScoutState) -> Literal["write_brief", "render_brief"]:
    """No postings for the job: nothing for an LLM to write about, so render the template brief."""
    frame = BriefFrame.model_validate(state["brief_frame"])
    return "render_brief" if frame.evidence_status == "none" else "write_brief"


def route_after_validate(state: ScoutState) -> Literal["write_brief", "render_brief"]:
    """Retry the brief once with the validation errors; otherwise render (template if still invalid)."""
    if state.get("brief_valid"):
        return "render_brief"
    if state.get("brief_draft") is None:
        return "render_brief"  # every model was down or invalid: asking again would not help
    if state.get("brief_attempts", 0) < _policy(state).max_brief_attempts:
        return "write_brief"
    return "render_brief"
