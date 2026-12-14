"""Intake and clarification: Step 1 and the Step 2 human-in-the-loop pause.

assess_request  LLM reads the request; Python validates it and decides what to ask.
ask_user        interrupt() ONLY. On resume LangGraph re-runs a node from its first
                line (verified), so this node must have no side effects: the questions
                were already written to state by assess_request, and are shown again
                from the checkpoint, never regenerated.

The two nodes form a bounded loop (assess -> ask -> assess ...). The router stops it
after policy.max_clarification_rounds; the last assess call is told to resolve
anything still unclear with the offered defaults, and Python records what it did.
"""

from __future__ import annotations

import logging
import re

from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, create_model

from scout.errors import ConfigError, LLMOutputError
from scout.memory import recall
from scout.models import (
    MARKETS,
    SUPPORTED_CURRENCIES,
    HiringRequest,
    ParsedRequest,
    Preferences,
    ProposedQuestion,
    QAPair,
    Question,
    RequestAssessment,
    RequestOverrides,
    RunPolicy,
)
from scout.prompts import assess_messages
from scout.state import ScoutContext, ScoutState

log = logging.getLogger(__name__)

# The assessment allows 1-3 questions. One question per topic (role, location) is what keeps
# it targeted, so in practice at most two are asked; the cap documents the outer limit.
MAX_QUESTIONS = 3
MAX_ANSWER_CHARS = 200
_SKIP_WORDS = {"", "skip", "default", "-", "?"}
_VAGUE_WORDS = {"not sure", "unsure", "idk", "i don't know", "dont know", "don't know", "dunno", "no idea"}
_COUNTRY_ALIASES = {
    "uk": "gb", "england": "gb", "scotland": "gb", "wales": "gb", "greatbritain": "gb", "unitedkingdom": "gb",
    "usa": "us", "unitedstates": "us", "unitedstatesofamerica": "us", "america": "us",
    # ISO alpha-3 codes for the 19 markets, in case the model answers with those.
    "gbr": "gb", "aut": "at", "aus": "au", "bel": "be", "bra": "br", "can": "ca", "che": "ch", "deu": "de",
    "esp": "es", "fra": "fr", "ind": "in", "ita": "it", "mex": "mx", "nld": "nl", "nzl": "nz", "pol": "pl",
    "sgp": "sg", "zaf": "za",
}  # fmt: skip
_BY_NAME = {re.sub(r"[^a-z]", "", m.name.lower()): code for code, m in MARKETS.items()}


# --- Pure helpers (unit-tested without a graph) -----------------------------------------
def _letters(text: str | None) -> str:
    return re.sub(r"[^a-z]", "", (text or "").lower())


def resolve_country(parsed: ParsedRequest) -> str | None:
    """The country code to use: from the code ('IND', 'U.S.' and 'uk' are accepted), else
    from the name. Returns an unsupported code as-is, and None when nothing is known."""
    for candidate in (_letters(parsed.country_code), _letters(parsed.country_name)):
        if not candidate:
            continue
        code = _COUNTRY_ALIASES.get(candidate, _BY_NAME.get(candidate, candidate))
        if code in MARKETS:
            return code
    code = _letters(parsed.country_code)
    return _COUNTRY_ALIASES.get(code, code) or None


def _valid_currency(code: str | None) -> str | None:
    code = (code or "").strip().upper()
    return code if code in SUPPORTED_CURRENCIES else None


def build_request(
    parsed: ParsedRequest, overrides: RequestOverrides, remembered: Preferences | None = None
) -> tuple[HiringRequest | None, list[Question]]:
    """Validate the LLM's reading. Returns the request, or the questions that block it.

    Deterministic checks only: role and location present, country known and covered.
    Missing information is asked as free text on purpose (no invented options or default).
    CLI flags win over parsed values, which win over remembered preferences (D93); the
    currency then defaults to the market's.
    """
    remembered = remembered or Preferences()
    problems: list[Question] = []
    role = (parsed.role or "").strip()
    location = (parsed.location or "").strip()
    code = resolve_country(parsed) if location else None

    if not role:
        problems.append(
            Question(id="", topic="role", text="Which role are you hiring for?", reason="no role given")
        )
    if not location:
        problems.append(
            Question(
                id="",
                topic="location",
                text="Where is the role based? (a city, region or country)",
                reason="no location given",
            )
        )
    elif code is None:
        problems.append(
            Question(
                id="",
                topic="location",
                text=f"Which country is {location} in?",
                reason=f"the country of {location} is unclear",
            )
        )
    elif code not in MARKETS:
        country = parsed.country_name or code.upper()
        problems.append(
            Question(
                id="",
                topic="location",
                text=f"Our job data does not cover {country}. Which location in a covered country "
                f"should I search? Covered: {', '.join(m.name for m in MARKETS.values())}.",
                reason=f"{country} is not one of the 19 markets the jobs API covers",
            )
        )
    if problems:
        return None, problems

    market = MARKETS[code]
    request = HiringRequest(
        role=role,
        location=location,
        location_scope=parsed.location_scope or "city",
        country_code=code,
        seniority=overrides.seniority or parsed.seniority or "any",
        work_mode=overrides.work_mode or parsed.work_mode or remembered.work_mode or "any",
        currency=overrides.currency
        or _valid_currency(parsed.currency)
        or remembered.currency
        or market.currency,
    )
    return request, []


def to_question(proposed: ProposedQuestion) -> Question:
    """Clean an LLM-proposed question: unique options, and a default that is one of them."""
    options = list(dict.fromkeys(o.strip() for o in proposed.options if o.strip()))[:5]
    by_key = {o.casefold(): o for o in options}
    default = proposed.default.strip()
    if options:  # case-insensitive match, so 'software' does not silently become options[0]
        default = by_key.get(default.casefold(), options[0])
    return Question(
        id="",
        topic=proposed.topic,
        text=proposed.question.strip(),
        options=options,
        default=default or None,
        reason=proposed.reason.strip(),
    )


def number_questions(questions: list[Question]) -> list[Question]:
    """One question per topic (the first wins, so validation problems beat LLM proposals),
    at most MAX_QUESTIONS, each with a stable id: q1, q2, ...

    Without the one-per-topic rule the live evaluation asked "Where is the role based?"
    (validation) and "What is the location for this role?" (LLM) in the same round.
    """
    kept: dict[str, Question] = {}
    for question in questions:
        kept.setdefault(question.topic, question)
    ordered = list(kept.values())[:MAX_QUESTIONS]
    return [q.model_copy(update={"id": f"q{i}"}) for i, q in enumerate(ordered, start=1)]


def _is_dont_know(text: str) -> bool:
    return text.strip(" .!?").casefold() in _VAGUE_WORDS


def resolve_answer(question: Question, answer: str, round_no: int) -> QAPair:
    """Turn raw input into the answer we use, deterministically:
    - a number picks that option (so every UI behaves like the CLI);
    - empty, 'skip' or "don't know" means "you choose": the offered default, recorded as such.
    Anything else is kept as typed, and the model reads it on the next assessment.
    Options and default are stored with the answer so later prompts can show them."""
    text = (answer or "").strip()[:MAX_ANSWER_CHARS]
    offered = {
        "round": round_no,
        "question": question.text,
        "options": question.options,
        "default": question.default,
    }
    if text.isdecimal() and 1 <= int(text) <= len(question.options):
        text = question.options[int(text) - 1]
    if text.lower() in _SKIP_WORDS or _is_dont_know(text):
        if question.default:
            return QAPair(**offered, answer=question.default, used_default=True)
        text = ""
    return QAPair(**offered, answer=text or "(no answer)")


def answers_schema(questions: list[Question]) -> type[BaseModel]:
    """The shape a resume value must have: {"answers": {<question id>: <text>}}.

    Built per pause, with unknown ids forbidden, so a UI that keys answers by "1"/"2"
    is rejected BEFORE LangGraph stores the value (the question stays pending), instead
    of every answer silently becoming the default. Verified to survive a restart.
    """
    by_id = create_model(
        "AnswersById", __config__=ConfigDict(extra="forbid"), **{q.id: (str, "") for q in questions}
    )
    return create_model("ClarificationReply", __config__=ConfigDict(extra="forbid"), answers=(by_id, ...))


def default_assumptions(
    request: HiringRequest,
    overrides: RequestOverrides,
    parsed: ParsedRequest,
    remembered: Preferences | None = None,
    said: str = "",
) -> list[str]:
    """Defaults applied to anything the recruiter did not specify (printed in the run notes),
    including every remembered preference that was used (D93). `said`: the request and the
    answers, to tell whether the recruiter named the country themselves."""
    remembered = remembered or Preferences()
    notes = []
    if request.seniority == "any" and not (overrides.seniority or parsed.seniority):
        notes.append("Seniority: all levels (not specified)")
    if not (overrides.work_mode or parsed.work_mode):
        if remembered.work_mode:
            notes.append(f"Work mode: {remembered.work_mode}, remembered from your earlier runs")
        else:
            notes.append("Work mode: any (not specified)")
    if not (overrides.currency or _valid_currency(parsed.currency)):
        local = request.market.currency
        if remembered.currency:
            notes.append(
                f"Currency: {remembered.currency}, remembered from your earlier runs"
                + (
                    f"; salaries stay in {local} as the employers wrote them, the band also in "
                    f"{remembered.currency}"
                    if remembered.currency != local
                    else ""
                )
            )
        else:
            notes.append(f"Currency: {request.currency}, the local currency of {request.market.name}")
    name = request.market.name
    if remembered.country == request.country_code and name.casefold() not in said.casefold():
        notes.append(
            f"Country: {name}, your usual market (remembered), offered as the default because the "
            "request names no country"
        )
    return notes


def answer_notes(qa_log: list[QAPair], request: HiringRequest) -> list[str]:
    """When intake finishes, say what each free-text answer of the last round led to.

    Written by Python, not the model, so an answer is never silently reinterpreted.
    Offered options and defaults need no note: the Q&A log already shows them.
    """
    if not qa_log:
        return []
    last = max(qa.round for qa in qa_log)
    notes = []
    for qa in qa_log:
        chosen = qa.answer.casefold() in {o.casefold() for o in qa.options}
        if qa.round != last or qa.used_default or chosen or qa.answer == "(no answer)":
            continue
        notes.append(
            f"Answer '{qa.answer}' to '{qa.question}': searched for {request.role} in {request.location}"
        )
    return notes


# --- Nodes ------------------------------------------------------------------------------
def assess_request(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Read the request (LLM), validate it (Python), and decide whether to ask."""
    llms = runtime.context.llms
    if llms is None:
        raise ConfigError("No LLM configured for this run.")
    # The Store is read once per run and the result kept in state (D93): a resumed run then makes
    # the same choices even if another run has since taught the Store something new.
    first_read = "remembered" not in state
    remembered = recall(runtime.store, runtime.context.user_id) if first_read else state["remembered"]
    snapshot = {"remembered": remembered} if first_read else {}
    usual = MARKETS[remembered.country].name if remembered.country else None
    policy = state.get("policy") or RunPolicy()
    overrides = state.get("overrides") or RequestOverrides()
    qa_log = state.get("qa_log", [])
    final = state.get("clarification_rounds", 0) >= policy.max_clarification_rounds

    try:
        assessment = llms.reason.invoke_structured(
            assess_messages(state["raw_request"], qa_log, final=final, usual_country=usual), RequestAssessment
        )
    except LLMOutputError as exc:  # the models answered, but never usably: retrying won't help
        log.warning("intake failed: %s", exc)
        return snapshot | {
            "needs_clarification": False,
            "abort_reason": "Could not read the request: the language models' answers did not fit "
            "the expected format, even after a retry. Try rephrasing the request.",
        }
    # LLMUnavailableError (outage, quota) is NOT caught: the run stops before this node, the
    # checkpoint keeps the user's answers, and `scout resume` retries from exactly here.

    request, problems = build_request(assessment.parsed, overrides, remembered)
    proposed = [to_question(q) for q in assessment.questions]
    questions = number_questions(problems + proposed)  # validation problems take priority

    if questions and not final:
        return snapshot | {"needs_clarification": True, "pending_questions": questions}

    if request is None:  # out of rounds and still no usable role, location or market
        reasons = "; ".join(q.reason for q in problems)
        return snapshot | {
            "needs_clarification": False,
            "pending_questions": [],
            "abort_reason": f"Cannot search: {reasons}.",
        }

    said = " ".join([state["raw_request"], *(qa.answer for qa in qa_log)])
    assumptions = default_assumptions(request, overrides, assessment.parsed, remembered, said)
    assumptions += assessment.assumptions
    assumptions += answer_notes(qa_log, request)
    if final:  # the model still saw ambiguity on the last round: we proceed, but say so
        assumptions += [f"Proceeded without clarifying: {q.reason}" for q in proposed]
    return snapshot | {
        "needs_clarification": False,
        "pending_questions": [],
        "request": request,
        "assumptions": assumptions,
    }


def ask_user(state: ScoutState) -> dict:
    """Pause the graph and wait for answers. interrupt() ONLY: this node re-runs on resume."""
    questions = state.get("pending_questions", [])
    round_no = state.get("clarification_rounds", 0) + 1
    policy = state.get("policy") or RunPolicy()
    reply = interrupt(
        {
            "kind": "clarification",  # lets a UI tell this pause apart from the plan review (Phase 6)
            "round": round_no,
            "final": round_no >= policy.max_clarification_rounds,  # unclear answers will use defaults
            "questions": [q.model_dump() for q in questions],
        },
        response_schema=answers_schema(questions),  # LangGraph validates the resume value with this
    )
    qa = [resolve_answer(q, getattr(reply.answers, q.id), round_no) for q in questions]
    return {"qa_log": qa, "clarification_rounds": round_no, "pending_questions": []}
