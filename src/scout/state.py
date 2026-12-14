"""Graph state (checkpointed) and run context (not checkpointed).

ScoutState is a TypedDict. Nodes return partial dicts and LangGraph merges
them; fields wrapped in Annotated[..., operator.add] are appended instead of
replaced. LangGraph does not validate node writes even for Pydantic states
(verified), so validation happens at the boundaries instead: LLM output, API
data and the final brief are Pydantic models.

ScoutContext carries per-run dependencies (settings, LLM clients, job source).
It is NOT checkpointed, which keeps API clients out of SQLite, so every
invoke, including a resume, must pass it again.

Fields are added phase by phase; each group below names the phase that uses it.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.config import Settings
from scout.llm import LLMBundle
from scout.models import (
    Brief,
    BriefDraft,
    BriefFrame,
    Funnel,
    HiringRequest,
    MarketStats,
    Posting,
    PostingReading,
    Preferences,
    QAPair,
    Question,
    RequestOverrides,
    RunPolicy,
    SearchAttempt,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    # --- Run input: written once by the CLI ---
    raw_request: str  # what the user typed, e.g. "Data Analyst, Bangalore"
    overrides: RequestOverrides  # optional --seniority / --work-mode / --currency flags
    auto_approve_plan: bool  # --yes: skip the plan-review pause
    run_started_at: datetime  # fixed "now", so posting ages are reproducible
    policy: RunPolicy  # thresholds the routing functions compare against

    # --- Clarification (Phase 5) ---
    remembered: Preferences  # the Store's preferences, read once per run so a resume decides the same (D93)
    request: HiringRequest  # the validated request; set once nothing blocks the search
    needs_clarification: bool  # routing flag written by assess_request
    pending_questions: list[Question]  # saved before pausing, so a resume never regenerates them
    qa_log: Annotated[list[QAPair], operator.add]  # every question asked and the answer used
    clarification_rounds: int  # how many times we have paused to ask
    assumptions: Annotated[list[str], operator.add]  # every default we applied, for the run notes
    abort_reason: str | None  # set when the request cannot be served (e.g. unsupported market)

    # --- Search (Phases 6-8) ---
    search_plan: SearchPlan  # the validated plan (= the search_jobs call), possibly edited by the user
    messages: Annotated[list[AnyMessage], add_messages]  # ONLY the search tool calls and their results
    search_attempts: Annotated[list[SearchAttempt], operator.add]  # what each search did, per query
    broaden_count: int  # how many times we broadened the search (at most policy.max_broaden_attempts)
    api_fatal: bool  # quota/auth failure: stop fetching, finish with what we have
    fetch_errors: Annotated[list[str], operator.add]
    postings: list[Posting]  # deduplicated union of everything fetched (replaced, not appended)
    funnel: Funnel  # counts after each filtering step

    # --- Analysis (Phases 9-10) ---
    analysed_batches: Annotated[list[int], operator.add]  # batch ids finished by the Send fan-out
    readings: Annotated[list[PostingReading], operator.add]  # what the LLM read, one per posting
    unread_ids: Annotated[list[str], operator.add]  # postings whose batch never got a valid answer
    batch_models: Annotated[list[str], operator.add]  # which model read each batch (D68)
    market: MarketStats  # every number the brief may use (aggregate_market, Python)

    # --- Brief (Phase 11) ---
    brief_frame: BriefFrame  # what Python decided: facts, confidence, outlook, title options (frame_brief)
    brief_attempts: int  # LLM drafts asked for (at most policy.max_brief_attempts)
    brief_draft: BriefDraft | None  # the LLM's latest draft (None: no usable answer)
    brief_writer: str | None  # the model that wrote it
    brief_failure: str | None  # why there is no LLM draft (every brief model down or invalid)
    brief_valid: bool
    validation_errors: list[str]  # Python's checks on the draft; shown to the LLM on its retry
    brief: Brief  # the final brief (brief.json)
    brief_source: Literal["llm", "template"]  # whose words: the LLM's, or Python's templates
    brief_markdown: str

    # --- Long-term memory (D93) ---
    learned: list[str]  # what this run taught the Store, e.g. ["currency USD"] (remember_preferences)


@dataclass
class ScoutContext:
    """Per-run dependencies, passed with every invoke and never checkpointed."""

    settings: Settings
    llms: LLMBundle | None = None  # built lazily by the CLI once a node needs an LLM
    job_source: Any = None  # a JobSource: live Adzuna or offline recordings (scout.sources)
    user_id: str = "local"  # whose preferences the Store keeps (scout.memory); one person per machine


def initial_state(
    raw_request: str,
    policy: RunPolicy,
    overrides: RequestOverrides | None = None,
    auto_approve_plan: bool = False,
) -> ScoutState:
    """The state a brand-new run starts from."""
    return ScoutState(
        raw_request=raw_request.strip(),
        overrides=overrides or RequestOverrides(),
        auto_approve_plan=auto_approve_plan,
        run_started_at=datetime.now(UTC),
        policy=policy,
        clarification_rounds=0,
        broaden_count=0,
        brief_attempts=0,
    )
