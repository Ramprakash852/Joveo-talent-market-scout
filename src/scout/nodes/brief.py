"""Brief nodes: Python frames, the LLM writes, Python checks and renders.

frame_brief     Python: the facts (numbers as placeholders, confidence, posting ids), the outlook
                label (a fixed rule) and the title options. Nothing here comes from an LLM.
write_brief     ONE LLM call with structured output (BriefDraft): which facts matter, and the
                words around Python's placeholders. On a retry it sees its rejected draft and why.
validate_brief  Python: every placeholder known, no digits or number words, the title one of the
                options... The problems go back to write_brief once (route_after_validate).
render_brief    Python: the Brief (JSON) and its Markdown, from the LLM's draft when it passed the
                checks, otherwise from Python's own template wording of the same facts. Every run
                ends with a complete brief.
"""

from __future__ import annotations

import logging

from langgraph.runtime import Runtime

from scout.analysis.framing import frame_brief as build_frame
from scout.analysis.framing import is_local, local_places, place_widened
from scout.analysis.market import market_stats
from scout.errors import ConfigError, LLMOutputError, LLMUnavailableError
from scout.evidence import audit
from scout.models import (
    BriefDraft,
    BriefFrame,
    Funnel,
    HiringRequest,
    MarketStats,
    Posting,
    PostingReading,
    QAPair,
    RunNotes,
    RunPolicy,
    SearchAttempt,
)
from scout.nodes.analyse import adzuna_counts, search_window
from scout.nodes.search import approved_titles
from scout.prompts import brief_messages
from scout.report import check_draft, compose, template_draft, to_markdown
from scout.state import ScoutContext, ScoutState

log = logging.getLogger(__name__)


def _attempts(state: ScoutState) -> list[SearchAttempt]:
    return [SearchAttempt.model_validate(a) for a in state.get("search_attempts", [])]


def frame_brief(state: ScoutState) -> dict:
    """Everything Python decides before the LLM writes (pure: safe to re-run on resume)."""
    request = HiringRequest.model_validate(state["request"])
    policy = state.get("policy") or RunPolicy()
    market = MarketStats.model_validate(state.get("market") or MarketStats())
    attempts = _attempts(state)
    local = None
    if place_widened(attempts):
        # The search looked beyond the requested place: judge the outlook on the place itself (D60).
        places = local_places(request, attempts)
        postings = [Posting.model_validate(p) for p in state.get("postings", [])]
        local = market_stats(
            request,
            policy,
            [p for p in postings if is_local(p, places)],
            [PostingReading.model_validate(r) for r in state.get("readings", [])],
            state.get("unread_ids", []),
            approved_titles(state),
            window_days=search_window(state),
            adzuna_counts=adzuna_counts(state),  # the first search was of the requested place
        )
    return {"brief_frame": build_frame(request, policy, market, local, attempts, search_problem(state))}


def search_problem(state: ScoutState) -> str | None:
    """Why the job search stopped, when an API error stopped it (D82): its last recorded error."""
    if not state.get("api_fatal"):
        return None
    errors = state.get("fetch_errors", [])
    return errors[-1] if errors else "the job API stopped answering"


def write_brief(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """One LLM call: the brief's words, with every number as a {placeholder}."""
    llms = runtime.context.llms
    if llms is None:
        raise ConfigError("No LLM configured for this run.")
    attempt = state.get("brief_attempts", 0) + 1
    frame = BriefFrame.model_validate(state["brief_frame"])
    request = HiringRequest.model_validate(state["request"])
    rejected = None
    if state.get("brief_draft") is not None and state.get("validation_errors"):
        rejected = (BriefDraft.model_validate(state["brief_draft"]), state["validation_errors"])
    try:
        draft, model = llms.brief.invoke_structured_with_model(
            brief_messages(request, frame, rejected), BriefDraft
        )
    except (LLMUnavailableError, LLMOutputError) as exc:
        # Unlike intake (D36), no stop: the LLM only writes words here. Every number, confidence
        # and the outlook are Python's, so the template brief loses wording, not facts (D75).
        log.warning("brief: no usable answer from any model (%s)", type(exc).__name__)
        kind = "was unavailable" if isinstance(exc, LLMUnavailableError) else "gave no valid answer"
        return {
            "brief_attempts": attempt,
            "brief_draft": None,
            "brief_writer": None,
            "brief_failure": f"Every brief model {kind}, so the words come from Python's templates.",
        }
    return {"brief_attempts": attempt, "brief_draft": draft, "brief_writer": model, "brief_failure": None}


def validate_brief(state: ScoutState) -> dict:
    """Python checks the draft; the problems are what the LLM sees if it gets another try."""
    draft = state.get("brief_draft")
    if draft is None:
        return {"brief_valid": False, "validation_errors": []}
    problems = check_draft(BriefDraft.model_validate(draft), BriefFrame.model_validate(state["brief_frame"]))
    return {"brief_valid": not problems, "validation_errors": problems}


def _notes(state: ScoutState, market: MarketStats, writer: str, why_template: str | None) -> list[str]:
    notes = [
        why_template or f"Words by {writer}; every number, confidence and the outlook label are Python's."
    ]
    frame = BriefFrame.model_validate(state["brief_frame"])
    if frame.currency_note:
        notes.append(frame.currency_note)
    notes.append(
        "Confidence: high from 30 postings, medium from 10, low below; one level lower when a finding "
        "covers under half of the postings, includes a wider area, or 20% or more could not be read. "
        "The outlook is never above medium: postings show demand, not how many candidates there are."
    )
    if market.newest_posting:
        notes.append(f"Ages count back from the newest posting found ({market.newest_posting:%Y-%m-%d}).")
    if market.salary_estimates_ignored:
        notes.append(
            f"Adzuna's salary estimates were ignored for {market.salary_estimates_ignored} postings: "
            "only employer-disclosed salaries count, and they are assumed to be annual."
        )
    if market.skills_dropped:
        notes.append(
            f"{market.skills_dropped} skills the LLM named were not in the posting text and were dropped."
        )
    if len(market.read_by) > 1:
        notes.append(
            "Postings read by: "
            + ", ".join(f"{m} ({n} batch{'' if n == 1 else 'es'})" for m, n in sorted(market.read_by.items()))
        )
    notes += [f"Search problem: {e}" for e in state.get("fetch_errors", [])]
    return notes


def render_brief(state: ScoutState) -> dict:
    """The Brief (JSON) and its Markdown: the LLM's words if they passed the checks, else the template."""
    frame = BriefFrame.model_validate(state["brief_frame"])
    market = MarketStats.model_validate(state.get("market") or MarketStats())
    valid = bool(state.get("brief_valid")) and state.get("brief_draft") is not None
    if valid:
        draft, writer, why = BriefDraft.model_validate(state["brief_draft"]), state["brief_writer"], None
    else:
        draft, writer = template_draft(frame), "template"
        if frame.evidence_status == "none":
            why = "No LLM call for the words: there were no postings to write about."
        elif state.get("brief_failure"):
            why = state["brief_failure"]
        else:
            tries = state.get("brief_attempts", 0)
            times = {1: "once", 2: "twice"}.get(tries, f"{tries} times")
            errors = "; ".join(state.get("validation_errors", [])[:2])
            why = f"The LLM's draft failed Python's checks {times} ({errors}); the words come from templates."
    notes = RunNotes(
        questions=[QAPair.model_validate(q) for q in state.get("qa_log", [])],
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        searches=_attempts(state),
        funnel=Funnel.model_validate(state.get("funnel") or Funnel()),
        postings_analysed=market.read,
        postings_not_read=market.not_read,
        notes=_notes(state, market, writer, why),
    )
    request = HiringRequest.model_validate(state["request"])
    postings = [Posting.model_validate(p) for p in state.get("postings", [])]
    checked = audit(
        request,
        state.get("policy") or RunPolicy(),
        frame,
        market,
        postings,
        [PostingReading.model_validate(r) for r in state.get("readings", [])],
        _attempts(state),
        search_window(state),
    )
    if checked.problems:  # a bug in our own counting: shown in the brief, never hidden (D78)
        log.error(
            "audit: %d figures do not match their postings: %s", len(checked.problems), checked.problems
        )
    brief = compose(
        request=request,
        frame=frame,
        draft=draft,
        written_by=writer,
        market=market,
        notes=notes,
        generated_at=state["run_started_at"],
        postings={p.id: p for p in postings},
        audit=checked,
    )
    return {
        "brief": brief,
        "brief_markdown": to_markdown(brief),
        "brief_source": "llm" if valid else "template",
    }
