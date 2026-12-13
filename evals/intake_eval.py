"""Live evaluation of the intake step on the real model.

Part 1, first-round decisions: for each hand-labelled request, did the graph pause
when it should (and not when it shouldn't), about exactly the right topics, and map
the place to the right Adzuna market?

Part 2, conversations: requests answered through the real pause/resume loop
(Command(resume=...) until no pause), checking the final request, the number of
pauses, and what was recorded as assumptions.

Usage (needs GEMINI_API_KEY and/or GROQ_API_KEY in .env; about 24 LLM calls):
    python evals/intake_eval.py
Writes docs/evals/intake.md.
"""

from __future__ import annotations

import sys
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from scout.config import REPO_ROOT, load_settings
from scout.graph import build_graph, open_checkpointer
from scout.llm import build_llms, enable_llm_cache
from scout.log import configure_logging
from scout.state import ScoutContext, initial_state

NONE: frozenset[str] = frozenset()
ROLE, LOCATION, BOTH = frozenset({"role"}), frozenset({"location"}), frozenset({"role", "location"})


@dataclass(frozen=True)
class Case:
    request: str
    topics: frozenset[str] | None  # expected round-1 question topics; None = either answer is defensible
    country: str | None  # expected market when no pause; None = not checked
    why: str
    role_lacks: str | None = None  # e.g. seniority words must not stay in the role


@dataclass(frozen=True)
class Conversation:
    request: str
    answers: list[dict[str, str]]  # per round: topic -> answer ("" = press Enter)
    expect_country: str
    expect_location: str | None = None  # substring of the final location
    max_pauses: int = 2
    expect_note: str | None = None  # substring that must appear in the assumptions
    why: str = ""


CASES = [
    Case("Data Analyst, Bangalore", NONE, "in", "specific title, known city"),
    Case("Engineer, Texas", BOTH, None, "broad role family and a whole state"),
    Case(
        "Senior Backend Engineer in Austin, TX",
        NONE,
        "us",
        "specific; seniority goes to its own field",
        "Senior",
    ),
    Case("Marketing Manager, London", NONE, "gb", "specific title despite the word 'Manager'"),
    Case("Registered Nurse, Sydney", NONE, "au", "specific title, known city"),
    Case("Nurse, Manchester", NONE, "gb", "'Nurse' is one job market on its own"),
    Case("Python developer, remote, Germany", NONE, "de", "a whole country is a valid search area"),
    Case("Analyst", BOTH, None, "broad role and no location"),
    Case("Data Scientist", LOCATION, None, "no location"),
    Case("Nurse, Dublin", LOCATION, None, "Ireland is not covered: ask for a covered market, nothing else"),
    Case("Accountant in Cambridge", None, None, "England or Massachusetts: either is defensible"),
    Case("Software Engineer, Paris", NONE, "fr", "Paris means France"),
    Case("Electrician, Toronto", NONE, "ca", "specific trade, known city"),
    Case("Engineer in Bangalore", ROLE, None, "broad role family, specific city"),
    Case("Data Analyst, Texas", LOCATION, None, "a whole state: one city or statewide?"),
]

CONVERSATIONS = [
    Conversation(
        "Engineer, Texas",
        [{"role": "Software", "location": "any"}],
        "us",
        "Texas",
        max_pauses=1,
        why="'any' means the broadest option, so no follow-up round",
    ),
    Conversation(
        "Engineer, Texas",
        [{"role": "not sure", "location": "not sure"}],
        "us",
        "Texas",
        max_pauses=1,
        why="'not sure' means 'you choose': the offered defaults, recorded as defaults, no extra round",
    ),
    Conversation(
        "Engineer, Texas",
        [{"role": "both", "location": "Austin"}, {"role": "", "location": ""}],
        "us",
        "Austin",
        max_pauses=2,
        expect_note="Answer 'both'",
        why="'both' is left to the model: at most one follow-up, and the outcome is recorded",
    ),
    Conversation(
        "Nurse, Dublin",
        [{"location": "London"}],
        "gb",
        "London",
        1,
        why="unsupported market fixed by the answer",
    ),
    Conversation(
        "Data Scientist", [{"location": "Berlin"}], "de", "Berlin", 1, why="missing location supplied"
    ),
]


@dataclass
class Runner:
    settings: object
    llms: object
    graph: object = field(init=False)

    def __post_init__(self) -> None:
        self.graph = build_graph(open_checkpointer(self.settings.cache_dir / "eval_checkpoints.sqlite"))

    def invoke(self, payload, thread: str):
        return self.graph.invoke(
            payload,
            {"configurable": {"thread_id": thread}},
            context=ScoutContext(settings=self.settings, llms=self.llms),
            version="v2",
            durability="exit",
        )

    def start(self, request: str, thread: str):
        return self.invoke(initial_state(request, self.settings.run_policy(), auto_approve_plan=True), thread)

    def values(self, thread: str) -> dict:
        return self.graph.get_state({"configurable": {"thread_id": thread}}).values


def first_round(runner: Runner) -> tuple[list[tuple], int, int]:
    rows, passed, scored = [], 0, 0
    for case in CASES:
        thread = uuid.uuid4().hex[:12]
        out = runner.start(case.request, thread)
        questions = out.interrupts[0].value["questions"] if out.interrupts else []
        topics = frozenset(q["topic"] for q in questions)
        request = runner.values(thread).get("request")
        ok = case.topics is None or topics == case.topics
        if ok and not questions and case.country:
            ok = request is not None and request.country_code == case.country
        if ok and case.role_lacks and request is not None:
            ok = case.role_lacks.lower() not in request.role.lower()
        if case.topics is not None:
            scored += 1
            passed += ok
        role = f"{request.role} ({request.seniority})" if request else "-"
        rows.append((case, topics, request.country_code if request else "-", role, questions, ok))
    return rows, passed, scored


def conversations(runner: Runner) -> tuple[list[tuple], int]:
    rows, passed = [], 0
    for conv in CONVERSATIONS:
        thread = uuid.uuid4().hex[:12]
        out, pauses = runner.start(conv.request, thread), 0
        while out.interrupts and pauses < 4:
            pending = out.interrupts[0]
            given = conv.answers[min(pauses, len(conv.answers) - 1)]
            answers = {q["id"]: given.get(q["topic"], "") for q in pending.value["questions"]}
            pauses += 1
            out = runner.invoke(Command(resume={pending.id: {"answers": answers}}), thread)
        values = runner.values(thread)
        request = values.get("request")
        notes = values.get("assumptions", [])
        ok = (
            request is not None
            and request.country_code == conv.expect_country
            and pauses <= conv.max_pauses
            and (conv.expect_location is None or conv.expect_location.lower() in request.location.lower())
            and (conv.expect_note is None or any(conv.expect_note in n for n in notes))
        )
        passed += ok
        final = (
            f"{request.role} · {request.location} ({request.location_scope}), {request.country_code}"
            if request
            else values.get("abort_reason", "-")
        )
        rows.append(
            (
                conv,
                pauses,
                final,
                [n for n in notes if not n.startswith(("Seniority", "Work mode", "Currency"))],
                ok,
            )
        )
    return rows, passed


def main() -> int:
    settings = load_settings()
    configure_logging("WARNING", settings.secret_values())
    if settings.llm_cache:
        enable_llm_cache(settings)
    llms = build_llms(settings)
    runner = Runner(settings, llms)
    console = Console()

    rows, passed, scored = first_round(runner)
    table = Table(title=f"Part 1, first-round decisions: {passed}/{scored} correct")
    for column in ("Request", "Expected topics", "Asked topics", "Market", "Role (seniority)", "OK"):
        table.add_column(column, overflow="fold")
    for case, topics, country, role, _questions, ok in rows:
        expected = "either" if case.topics is None else (", ".join(sorted(case.topics)) or "no pause")
        table.add_row(
            case.request, expected, ", ".join(sorted(topics)) or "no pause", country, role, "✓" if ok else "✗"
        )
    console.print(table)

    conv_rows, conv_passed = conversations(runner)
    table = Table(title=f"Part 2, conversations: {conv_passed}/{len(CONVERSATIONS)} correct")
    for column in ("Request", "Answers", "Pauses", "Final request", "OK"):
        table.add_column(column, overflow="fold")
    for conv, pauses, final, _notes, ok in conv_rows:
        table.add_row(
            conv.request, " → ".join(str(a) for a in conv.answers), str(pauses), final, "✓" if ok else "✗"
        )
    console.print(table)

    answered = Counter(llms.reason.answered_by)
    console.print(f"Answered by: {dict(answered)}")
    _write_report(rows, passed, scored, conv_rows, conv_passed, answered)
    return 0 if passed == scored and conv_passed == len(CONVERSATIONS) else 1


def _write_report(rows, passed, scored, conv_rows, conv_passed, answered) -> None:
    lines = [
        "# Intake evaluation",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Calls answered by: "
        + ", ".join(f"`{model}` ×{n}" for model, n in answered.items())
        + ".",
        "",
        f"## Part 1: first-round decisions, **{passed}/{scored}** correct",
        "",
        "Scored on the exact set of question topics (an extra question is a failure), the market when "
        "there is no pause, and seniority words kept out of the role. *either* rows are shown, not scored.",
        "",
        "| Request | Expected topics | Asked topics | Market | Role (seniority) | Questions asked | OK "
        "| Why this label |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case, topics, country, role, questions, ok in rows:
        expected = "either" if case.topics is None else (", ".join(sorted(case.topics)) or "no pause")
        asked = (
            "<br>".join(
                f"{q['text']} (options: {' / '.join(q['options']) or 'free text'}; "
                f"default: {q['default'] or '-'})"
                for q in questions
            ).replace("|", "/")
            or "-"
        )
        lines.append(
            f"| {case.request} | {expected} | {', '.join(sorted(topics)) or 'no pause'} | {country} | {role} "
            f"| {asked} | {'✓' if ok else '✗'} | {case.why} |"
        )
    lines += [
        "",
        f"## Part 2: conversations through pause and resume, **{conv_passed}/{len(conv_rows)}** correct",
        "",
        "| Request | Answers per round | Pauses | Final request | Notes recorded | OK | What it tests |",
        "|---|---|---|---|---|---|---|",
    ]
    for conv, pauses, final, notes, ok in conv_rows:
        answers = " → ".join(", ".join(f"{k}: {v or '(Enter)'}" for k, v in a.items()) for a in conv.answers)
        noted = "<br>".join(notes).replace("|", "/") or "-"
        lines.append(
            f"| {conv.request} | {answers} | {pauses} | {final} | {noted} "
            f"| {'✓' if ok else '✗'} | {conv.why} |"
        )
    target = REPO_ROOT / "docs" / "evals" / "intake.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
