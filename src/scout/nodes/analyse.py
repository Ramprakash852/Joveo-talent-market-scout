"""Analysis nodes: the LLM reads each batch of postings (fanned out with Send), then Python
computes every market number (Phase 9).

analyse_batch     One Send task per batch of up to 20 postings: ONE LLM call returns one
                  PostingReading per posting (same job? level, skills, work mode, years). The
                  answer must cover exactly the batch's ids, checked inside the LLM chain so a
                  wrong answer gets one repair round. Still wrong: the batch is recorded as not
                  read and the run goes on. A provider outage stops the run where it can resume.
aggregate_market  Pure Python (analysis/market.py): evidence set, titles, skills grounded in the
                  text, salary band from disclosed salaries only, demand signals, with posting ids.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from langgraph.runtime import Runtime

from scout.analysis.framing import place_widened
from scout.analysis.market import market_stats
from scout.errors import ConfigError, LLMOutputError
from scout.models import (
    BatchReading,
    Funnel,
    HiringRequest,
    Posting,
    PostingReading,
    RunPolicy,
    SearchAttempt,
)
from scout.nodes.search import approved_titles
from scout.prompts import read_messages
from scout.state import ScoutContext, ScoutState

log = logging.getLogger(__name__)


def same_ids(expected: list[str]):
    """A check for the LLM's answer: one reading for each posting of the batch, no more."""

    def check(answer: BatchReading) -> None:
        got = Counter(r.id for r in answer.readings)
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        repeated = sorted(i for i, n in got.items() if n > 1)
        if missing or extra or repeated:
            raise ValueError(
                f"give exactly one reading per posting id; missing {missing[:10]}, "
                f"unknown {extra[:10]}, repeated {repeated[:10]}"
            )

    return check


def analyse_batch(payload: dict[str, Any], runtime: Runtime[ScoutContext]) -> dict:
    """Read ONE batch (the Send payload, not the whole state) with one LLM call."""
    llms = runtime.context.llms
    if llms is None:
        raise ConfigError("No LLM configured for this run.")
    request = HiringRequest.model_validate(payload["request"])
    postings = [Posting.model_validate(p) for p in payload["postings"]]
    ids = [p.id for p in postings]
    done = {"analysed_batches": [payload["batch_id"]]}
    try:
        answer, model = llms.extract.invoke_structured_with_model(
            read_messages(request, postings), BatchReading, check=same_ids(ids)
        )
    except LLMOutputError as exc:  # answered, but never validly: these postings stay unread
        log.warning("batch %s could not be read: %s", payload["batch_id"], exc)
        return {**done, "unread_ids": ids}
    # LLMUnavailableError (an outage) and LLMQuotaError (a rate limit or quota, D69) are not
    # caught: the run stops and `scout resume` re-reads only the batches not yet read.
    return {**done, "readings": answer.readings, "batch_models": [model]}


def _attempts(state: ScoutState) -> list[SearchAttempt]:
    return [SearchAttempt.model_validate(a) for a in state.get("search_attempts", [])]


def search_window(state: ScoutState) -> int | None:
    """The longest date window any search used (None before any search ran)."""
    windows = [SearchAttempt.model_validate(a).max_days_old for a in state.get("search_attempts", [])]
    return max(windows, default=None)


def adzuna_counts(state: ScoutState) -> tuple[int, int] | None:
    """Adzuna's (7-day, 30-day) counts for the requested title, when the first search sampled the
    market (D88). They describe the requested place: the first search's."""
    attempts = [SearchAttempt.model_validate(a) for a in state.get("search_attempts", [])]
    if not attempts or not attempts[0].queries:
        return None
    first = attempts[0].queries[0]
    if first.recent_matches is None or not first.total_matches:
        return None
    return first.recent_matches, first.total_matches


def aggregate_market(state: ScoutState) -> dict:
    """Every number the brief may use, in Python, from the postings and the readings."""
    readings = [PostingReading.model_validate(r) for r in state.get("readings", [])]
    policy = state.get("policy") or RunPolicy()
    stats = market_stats(
        HiringRequest.model_validate(state["request"]),
        policy,
        [Posting.model_validate(p) for p in state.get("postings", [])],
        readings,
        state.get("unread_ids", []),
        approved_titles(state) if state.get("search_plan") else [],
        read_by=Counter(state.get("batch_models", [])),
        window_days=search_window(state),
        # A widened search mixes places: the counts then describe only the requested place (frame_brief).
        adzuna_counts=None if place_widened(_attempts(state)) else adzuna_counts(state),
    )
    funnel = (state.get("funnel") or Funnel()).model_copy(
        update={"relevant_llm": stats.same_job, "with_disclosed_salary": stats.salary_disclosed}
    )
    return {"market": stats, "funnel": funnel}
