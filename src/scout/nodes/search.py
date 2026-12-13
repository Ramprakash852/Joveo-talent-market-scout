"""Search nodes: plan, review, fetch, collect, broaden.

Phases 6-8 replace these stubs. In the skeleton, collect_postings finds
nothing, so the real routing exercises the bounded broaden loop (exactly
max_broaden_attempts retries) before moving on.
"""

from __future__ import annotations

from scout.models import Funnel
from scout.state import ScoutState


def plan_search(state: ScoutState) -> dict:
    """STUB: Phase 6 makes the LLM's tool call the search plan."""
    return {}


def review_plan(state: ScoutState) -> dict:
    """STUB: Phase 6 (Tier B) adds the optional plan-approval pause."""
    return {}


def fetch_postings(state: ScoutState) -> dict:
    """STUB: Phase 7 replaces this with a ToolNode running the search_jobs tool."""
    return {}


def collect_postings(state: ScoutState) -> dict:
    """STUB: finds no postings, which drives the broaden loop in the skeleton."""
    return {"postings": [], "funnel": Funnel()}


def broaden_search(state: ScoutState) -> dict:
    """STUB: only counts the attempt. Phase 8 lets the LLM choose broader queries."""
    return {"broaden_count": state.get("broaden_count", 0) + 1}
