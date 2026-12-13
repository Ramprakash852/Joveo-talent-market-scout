"""Command-line interface: `scout run`, `scout resume`, `scout graph`, `scout doctor`.

The CLI owns everything human-facing (prompts, progress, files). The graph
stays UI-free, so a web UI can drive the same graph later.

Text that is not ours (the user's request, model output, error messages) is
always printed as rich.text.Text, never as Rich markup: a stray "[/x]" would
otherwise crash the output, and "[...]" parts would silently disappear.
"""

from __future__ import annotations

import logging
import math
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from typing import Annotated, Any

import typer
from langgraph.types import Command
from pydantic import ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from scout import __version__
from scout.config import REPO_ROOT, SECRET_FIELDS, Settings, load_settings
from scout.errors import ScoutError, ThreadNotFoundError
from scout.evidence import disclosed_pay, newest_first, place_of, safe_link, why_left_out
from scout.graph import build_graph, mermaid, open_checkpointer
from scout.llm import build_llms, enable_llm_cache, model_name, ping
from scout.log import configure_logging, scrub
from scout.models import (
    Brief,
    BriefFrame,
    Funnel,
    HiringRequest,
    MarketStats,
    Posting,
    PostingReading,
    RequestOverrides,
    SearchPlan,
)
from scout.report import all_values, fill
from scout.sources import OfflineSource, make_job_source
from scout.sources.adzuna import CallCounter
from scout.state import ScoutContext, initial_state
from scout.tools import max_postings_per_run

# The longest legal path is about 22 steps. A low limit turns a routing bug into a fast,
# clear error instead of thousands of steps (LangGraph's default is far higher).
RECURSION_LIMIT = 50
MAX_REQUEST_CHARS = 500  # a request is a role and a place, not a pasted job description
# Exit codes: 0 brief produced, 1 error, 2 usage or configuration, 3 stopped without a brief,
# 130 interrupted (Ctrl+C or input closed). Every non-zero exit after a run started keeps its checkpoint.

app = typer.Typer(
    help="Talent Market Scout: turn a hiring request into an evidence-backed market brief.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,  # never dump local variables (they may hold secrets)
)
console = Console()  # Rich looks up sys.stdout when it writes, so the callback below still applies
log = logging.getLogger("scout.cli")


@app.callback()
def _force_utf8() -> None:
    # Windows consoles default to cp1252, where characters such as the rupee sign make
    # Rich crash when output is redirected, and piped answers such as "Kraków" arrive garbled
    # (verified). Runs before every command.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _print_error(message: str) -> None:
    console.print(Text.assemble(("Error: ", "bold red"), scrub(message)))


def friendly_errors(command: Callable[..., None]) -> Callable[..., None]:
    """Every error becomes one redacted line and an exit code, never a raw traceback."""

    @wraps(command)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            command(*args, **kwargs)
        except (typer.Exit, typer.Abort, typer.BadParameter):
            raise  # Typer's own control flow (exit codes, usage errors)
        except ScoutError as exc:
            _print_error(str(exc))
            raise typer.Exit(exc.exit_code) from None
        except (KeyboardInterrupt, EOFError):  # Ctrl+C, or input closed while waiting for an answer
            console.print("\n[yellow]Stopped.[/yellow]")
            raise typer.Exit(130) from None
        except Exception as exc:  # a bug or an unexpected library error
            log.debug("Unexpected error", exc_info=exc)  # full traceback, redacted, at LOG_LEVEL=DEBUG
            _print_error(f"unexpected {type(exc).__name__}: {exc} (set LOG_LEVEL=DEBUG for details)")
            raise typer.Exit(1) from None

    return wrapper


@contextmanager
def _resume_hint(thread_id: str) -> Iterator[None]:
    """If anything stops the run, say how to continue it: the checkpoint is already saved."""
    try:
        yield
    except (typer.Exit, typer.Abort):
        raise
    except BaseException:
        console.print(Text(f"Progress is saved. Continue with: scout resume {thread_id}", style="yellow"))
        raise


def _setup(*, use_llm_cache: bool = True) -> Settings:
    settings = load_settings()
    configure_logging(settings.log_level, settings.secret_values())
    settings.export_tracing_env()
    if use_llm_cache and settings.llm_cache:
        enable_llm_cache(settings)
    return settings


def _context(settings: Settings) -> ScoutContext:
    # Context is not checkpointed: `run` and `resume` both rebuild it (verified requirement).
    return ScoutContext(settings=settings, llms=build_llms(settings), job_source=make_job_source(settings))


def _config(settings: Settings, thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": settings.max_concurrency,  # parallel Send tasks, kept under free-tier limits
        "recursion_limit": RECURSION_LIMIT,
    }


def _stream(graph: Any, payload: Any, config: dict[str, Any], context: ScoutContext) -> None:
    """Run (or continue) the graph, printing each node as it finishes."""
    funnel = (graph.get_state(config).values or {}).get("funnel")  # on resume: the saved one

    def batches() -> int | None:
        distinct = (funnel.unique - funnel.reposts) if funnel else 0
        return math.ceil(distinct / context.settings.batch_size) if distinct else None

    for part in graph.stream(
        payload,
        config,
        context=context,
        stream_mode=["updates", "custom"],
        version="v2",
        durability="sync",  # checkpoint after every step, so even a hard crash can be resumed
    ):
        if part["type"] == "updates":
            data = part["data"]
            # On resume, steps that had already finished are replayed from the checkpoint.
            restored = bool((data.get("__metadata__") or {}).get("cached"))
            for node, update in data.items():
                if node.startswith("__"):  # __interrupt__ / __metadata__ are not nodes
                    continue
                note = " (restored from checkpoint)" if restored else ""
                console.print(Text.assemble(("  ✓ ", "green"), node, (note, "dim")))
                if isinstance(update, dict) and isinstance(update.get("funnel"), Funnel):
                    funnel = update["funnel"]
                if node == "analyse_batch":
                    _describe_batch(update, batches())
                else:
                    _describe(update)
        elif part["type"] == "custom":
            console.print(Text(f"    {part['data']}", style="dim"))


def _describe(update: Any) -> None:
    """Show what a node decided, where the user should see it (e.g. how the request was read)."""
    if not isinstance(update, dict):
        return
    request = update.get("request")
    if isinstance(request, HiringRequest):
        console.print(
            Text(
                f"    Understood: {request.role} · {request.location} ({request.location_scope}), "
                f"{request.market.name} · seniority {request.seniority} · work mode {request.work_mode} "
                f"· {request.currency}",
                style="cyan",
            )
        )
    plan = update.get("search_plan")
    if isinstance(plan, SearchPlan):
        console.print(Text(f"    Plan: {_plan_line(plan)}", style="cyan"))
    for attempt in update.get("search_attempts") or []:
        console.print(
            Text(
                f"    Searched {attempt.source}, {attempt.where} ({attempt.scope}), "
                f"last {attempt.max_days_old} days: {attempt.new_postings} postings not seen before",
                style="cyan",
            )
        )
        for query in attempt.queries:
            if query.skipped or query.error:
                detail = query.skipped or f"failed: {query.error}"
            else:
                detail = f"{query.fetched} of {query.total_matches} matches (pages {query.pages})"
            console.print(Text(f"      {query.title}: {detail}", style="cyan"))
    funnel = update.get("funnel")
    if update.get("search_attempts") and funnel is not None:
        distinct = funnel.unique - funnel.reposts
        console.print(
            Text(
                f"    Postings so far: {distinct} distinct ({funnel.fetched} fetched, "
                f"{funnel.reposts} reposts); {funnel.relevant_prescreen} match the job titles",
                style="cyan",
            )
        )
    for error in update.get("fetch_errors") or []:
        console.print(Text(f"    search problem: {error}", style="yellow"))
    market = update.get("market")
    if isinstance(market, MarketStats):
        _describe_market(market)
    for assumption in update.get("assumptions") or []:
        console.print(Text(f"    assumption: {assumption}", style="dim"))
    _describe_brief(update)


def _describe_brief(update: dict[str, Any]) -> None:
    """The brief steps: what Python decided, which model wrote, and why a draft was rejected."""
    frame = update.get("brief_frame")
    if isinstance(frame, BriefFrame):
        o = frame.outlook
        console.print(
            Text(
                f"    Outlook: {o.label} ({o.confidence} confidence) · evidence {frame.evidence_status} "
                f"· {len(frame.facts)} facts for the LLM to choose from",
                style="cyan",
            )
        )
        if frame.banner:
            console.print(Text(f"    {frame.banner}", style="yellow"))
    if "brief_writer" in update:
        if update.get("brief_writer"):
            attempt = update.get("brief_attempts", 1)
            console.print(Text(f"    Draft {attempt} written by {update['brief_writer']}", style="cyan"))
        elif update.get("brief_failure"):
            console.print(Text(f"    {update['brief_failure']}", style="yellow"))
    if update.get("brief_valid") is False and update.get("validation_errors"):
        errors = update["validation_errors"]
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        console.print(Text(f"    Draft rejected: {'; '.join(errors[:3])}{more}", style="yellow"))
    if update.get("brief_source"):
        console.print(Text(f"    Brief ready (words: {update['brief_source']})", style="cyan"))


def _describe_batch(update: Any, total: int | None) -> None:
    """One line per batch read: progress at scale, and which model did the reading (D68)."""
    if not isinstance(update, dict):
        return
    number = (update.get("analysed_batches") or [0])[0] + 1
    label = f"batch {number} of {total}" if total else f"batch {number}"
    if update.get("unread_ids"):
        unread = len(update["unread_ids"])
        console.print(
            Text(f"    {label}: could not read {unread} postings (no valid answer)", style="yellow")
        )
        return
    readings = update.get("readings") or []
    same = sum(PostingReading.model_validate(r).same_job for r in readings)
    model = (update.get("batch_models") or ["?"])[0]
    console.print(
        Text(f"    Read {label}: {len(readings)} postings, {same} the same job ({model})", style="cyan")
    )


def _describe_market(market: MarketStats) -> None:
    lines = [
        f"Read {market.read} of {market.distinct} postings: {market.same_job} the same job, "
        f"{market.evidence} at the requested level",
        f"Skills named in {market.skills_named_in} of {market.evidence}: "
        + (", ".join(f"{s.name} ({s.postings})" for s in market.skills[:6]) or "none"),
    ]
    band = market.salary
    if band:
        lines.append(
            f"Salary from {band.disclosed} employer-disclosed figures: {band.low:,.0f} - {band.high:,.0f} "
            f"{band.currency} ({band.basis}), median {band.median:,.0f}, confidence {band.confidence}"
        )
    else:
        lines.append(f"Salary: {market.salary_disclosed} employer-disclosed figures, too few for a band")
    if len(market.read_by) > 1:  # a fallback model read some batches: say so
        lines.append("Batches read by: " + ", ".join(f"{m} ({n})" for m, n in sorted(market.read_by.items())))
    for line in lines:
        console.print(Text(f"    {line}", style="cyan"))


def _titles_text(plan: SearchPlan) -> str:
    return " · ".join(f"{q.title}{'' if q.match == 'title' else ' (keywords)'}" for q in plan.queries)


def _plan_line(plan: SearchPlan) -> str:
    return (
        f"{_titles_text(plan)} | {plan.where} ({plan.scope}) | last {plan.max_days_old} days "
        f"| target {plan.target_postings} postings"
    )


def _choose(prompt: str, allowed: set[str], hint: str) -> str:
    """Ask until the answer is one of `allowed` (compared in lower case)."""
    while (answer := _read(Text(prompt)).lower()) not in allowed:
        console.print(Text(f"   {hint}", style="yellow"))
    return answer


def _review(payload: dict[str, Any]) -> dict[str, Any]:
    """The plan-review pause: Enter approves; 'e' edits titles, place, scope or window."""
    plan = SearchPlan.model_validate(payload["plan"])
    max_titles = payload.get("max_titles", 3)
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row(Text("Titles", style="bold"), Text(_titles_text(plan)))
    table.add_row(Text("Where", style="bold"), Text(f"{plan.where} ({plan.scope})"))
    table.add_row(Text("Window", style="bold"), Text(f"last {plan.max_days_old} days"))
    table.add_row(Text("Target", style="bold"), Text(f"up to {plan.target_postings} postings"))
    console.print(Panel(table, title="Search plan · review", border_style="yellow"))
    choice = _choose(
        "   Enter = search with this plan, e = edit",
        {"", "y", "yes", "e", "edit"},
        "Press Enter to search with this plan, or type e to edit it",
    )
    if choice not in {"e", "edit"}:
        return {}  # approved as is
    edits: dict[str, Any] = {}
    titles = _read(Text(f"   Titles, comma-separated, up to {max_titles} (Enter keeps them)"))
    if titles:
        edits["titles"] = [t.strip() for t in titles.split(",") if t.strip()]
    where = _read(Text(f"   Where (Enter keeps '{plan.where}')"))
    if where:
        edits["where"] = where
        scope = _choose(
            f"   Is that a city, region or country? (Enter keeps '{plan.scope}')",
            {"", "city", "region", "country"},
            "Please type city, region or country",
        )
        if scope:
            edits["scope"] = scope
    days = _choose(
        "   Window: 30, 60 or 90 days (Enter keeps it)", {"", "30", "60", "90"}, "Please type 30, 60 or 90"
    )
    if days:
        edits["max_days_old"] = int(days)
    return edits


def _ask(payload: dict[str, Any]) -> dict[str, str]:
    """Show the saved questions and collect answers: an option number, free text, or Enter."""
    questions = payload.get("questions", [])
    console.print(
        Panel(
            Text(f"I need {len(questions)} detail(s) before searching."),
            title=f"Clarification · round {payload.get('round', 1)}",
            border_style="yellow",
        )
    )
    if payload.get("final"):
        console.print(Text("Last round: an unclear answer falls back to the default.", style="dim"))
    answers: dict[str, str] = {}
    for number, question in enumerate(questions, start=1):
        console.print(Text(f"\n{number}. {question['text']}", style="bold"))
        options = question.get("options") or []
        for i, option in enumerate(options, start=1):
            console.print(Text(f"   {i}) {option}"))
        default = question.get("default")
        hint = f"number or text, Enter = {default}" if default else "type your answer"
        raw = _read(Text(f"   Answer ({hint})"))
        # isdecimal (not isdigit): exactly what int() accepts, so "²" can't crash the run.
        while options and raw.isdecimal() and not 1 <= int(raw) <= len(options):
            raw = _read(Text(f"   Please pick 1-{len(options)}, or type an answer"))
        answers[question["id"]] = raw  # numbers and "" (= default) are resolved inside the graph
    return answers


def _read(prompt: Text) -> str:
    try:
        return Prompt.ask(prompt, default="", show_default=False, console=console).strip()
    except RuntimeError as exc:  # input(): lost sys.stdin -> treat like a closed input
        raise EOFError(str(exc)) from None


def _answer_until_done(graph: Any, config: dict[str, Any], context: ScoutContext) -> None:
    """While the run is paused, ask the saved questions and resume the SAME thread."""
    while (snapshot := graph.get_state(config)).interrupts:
        resume = {}
        for pending in snapshot.interrupts:
            kind = pending.value.get("kind")
            # Always an id-keyed map: never send {} as the whole resume (it silently re-runs the
            # paused node, verified). An empty review inside the map is fine: it means "approved".
            if kind == "clarification":
                resume[pending.id] = {"answers": _ask(pending.value)}
            elif kind == "plan_review":
                resume[pending.id] = _review(pending.value)
            else:
                raise ScoutError(f"This run is paused for {kind!r}, which this version cannot answer.")
        _stream(graph, Command(resume=resume), config, context)


def _show_outcome(graph: Any, config: dict[str, Any], thread_id: str, settings: Settings) -> None:
    """Print the brief and save it as JSON and Markdown, or say why there is none (exit 3)."""
    values = graph.get_state(config).values
    stopped = values.get("abort_reason") or (None if values.get("request") else "No validated request.")
    if stopped:
        console.print(Panel(Text(stopped), title="Stopped", border_style="red"))
        raise typer.Exit(3)
    markdown = values.get("brief_markdown", "")
    console.print()
    console.print(Markdown(markdown))
    brief = values.get("brief")
    if isinstance(brief, Brief):
        folder = settings.runs_dir / thread_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (folder / "brief.md").write_text(markdown, encoding="utf-8")
        console.print(Text(f"\nSaved {folder / 'brief.json'} and brief.md", style="dim"))
    console.print(f"[dim]thread {thread_id}[/dim]")


@app.command()
@friendly_errors
def run(
    request: Annotated[str, typer.Argument(help='Hiring request, e.g. "Data Analyst, Bangalore"')],
    seniority: Annotated[str | None, typer.Option(help="any | entry | mid | senior | lead")] = None,
    work_mode: Annotated[
        str | None, typer.Option("--work-mode", help="any | onsite | hybrid | remote")
    ] = None,
    currency: Annotated[str | None, typer.Option(help="ISO currency code, e.g. USD")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the plan-review pause")] = False,
) -> None:
    """Start a new run."""
    if not request.strip():
        raise typer.BadParameter("the hiring request is empty")
    if len(request) > MAX_REQUEST_CHARS:
        raise typer.BadParameter(f"keep it short: a role and a location (max {MAX_REQUEST_CHARS} characters)")
    try:
        overrides = RequestOverrides(
            seniority=seniority, work_mode=work_mode, currency=currency.upper() if currency else None
        )
    except ValidationError as exc:
        fields = ", ".join(f"--{str(err['loc'][0]).replace('_', '-')}" for err in exc.errors())
        raise typer.BadParameter(f"invalid value for {fields}") from None
    settings = _setup()

    thread_id = uuid.uuid4().hex[:12]
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    config = _config(settings, thread_id)
    context = _context(settings)
    console.print(Panel.fit(Text(request), title=f"New run · thread {thread_id}"))
    with _resume_hint(thread_id):
        _stream(graph, initial_state(request, settings.run_policy(), overrides, yes), config, context)
        _answer_until_done(graph, config, context)
    _show_outcome(graph, config, thread_id, settings)


@app.command()
@friendly_errors
def resume(thread_id: Annotated[str, typer.Argument(help="Thread id printed by `scout run`")]) -> None:
    """Continue a paused or interrupted run from its last checkpoint."""
    settings = _setup()
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    config = _config(settings, thread_id)
    snapshot = graph.get_state(config)  # reads the checkpoint only; nothing runs
    if snapshot.created_at is None:
        raise ThreadNotFoundError(f"No saved run with thread id {thread_id!r}.")
    context = _context(settings)
    with _resume_hint(thread_id):
        if snapshot.interrupts:
            # The questions come from the checkpoint: no node runs and no LLM is called to show them.
            console.print("This run is waiting for your answers.")
            _answer_until_done(graph, config, context)
        elif snapshot.next or snapshot.tasks:
            console.print(f"Continuing an interrupted run at: {', '.join(snapshot.next)}")
            _stream(graph, None, config, context)  # None = continue from the last checkpoint
            _answer_until_done(graph, config, context)
        else:
            console.print("This run has already finished.")
    _show_outcome(graph, config, thread_id, settings)


@app.command()
@friendly_errors
def evidence(
    thread_id: Annotated[str, typer.Argument(help="Thread id printed by `scout run`")],
    fact: Annotated[
        str | None, typer.Argument(help="A finding's id, e.g. pay or skills; omit for every evidence posting")
    ] = None,
    rejected: Annotated[
        bool, typer.Option("--rejected", help="List the postings left out, and why, instead")
    ] = False,
) -> None:
    """Show the postings behind a finding of a finished run (from the checkpoint: no LLM, no API)."""
    settings = _setup(use_llm_cache=False)
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    snapshot = graph.get_state(_config(settings, thread_id))
    if snapshot.created_at is None:
        raise ThreadNotFoundError(f"No saved run with thread id {thread_id!r}.")
    values = snapshot.values
    brief = values.get("brief")
    if not isinstance(brief, Brief):
        raise ScoutError(f"This run has no brief yet. Finish it first: scout resume {thread_id}")
    request = brief.request
    postings = {p.id: Posting.model_validate(p) for p in values.get("postings", [])}
    refs = {e.id: e.ref for e in brief.evidence}

    if rejected:
        readings = {r.id: PostingReading.model_validate(r) for r in values.get("readings", [])}
        unread = set(values.get("unread_ids", []))
        rows = [
            (p, reason)
            for p in postings.values()
            if (reason := why_left_out(p, readings.get(p.id), request, unread)) is not None
        ]
        table = Table(title=f"{len(rows)} postings collected but left out of the evidence")
        for column in ("Id", "Title", "Employer", "Why", "Link"):
            table.add_column(column, overflow="fold")
        for p, reason in sorted(rows, key=lambda row: (row[1], row[0].title, row[0].id)):
            table.add_row(
                Text(p.id), Text(p.title), Text(p.company or "?"), Text(reason), Text(safe_link(p.url) or "")
            )
        console.print(table)
        return

    frame = BriefFrame.model_validate(values["brief_frame"])
    if fact is None:
        chosen, heading = set(brief.market.evidence_ids), f"The {brief.market.evidence} evidence postings"
    else:
        found = next((f for f in frame.facts if f.id == fact), None)
        if found is None:
            raise typer.BadParameter(
                f"unknown finding {fact!r}; this brief has: {', '.join(f.id for f in frame.facts)}"
            )
        chosen = set(found.ids)
        heading = f"{fill(found.statement, all_values(frame))} ({found.confidence} confidence: {found.basis})"
    table = Table(title=heading, title_justify="left")
    for column in ("Ref", "Posted", "Title", "Employer", "Place", "Disclosed pay", "Link"):
        table.add_column(column, overflow="fold")
    for p in newest_first([postings[i] for i in chosen if i in postings]):
        table.add_row(
            Text(refs.get(p.id, "-")),
            Text(f"{p.created:%Y-%m-%d}" if p.created else "?"),
            Text(p.title),
            Text(p.company or "?"),
            Text(place_of(p) or "?"),
            Text(disclosed_pay(p, request.market.currency) or ""),
            Text(safe_link(p.url) or ""),
        )
    console.print(table)
    if not chosen:
        console.print(Text("No postings behind this finding.", style="yellow"))


@app.command("graph")
def graph_command(
    out: Annotated[str | None, typer.Option(help="Write the Mermaid text to this file")] = None,
) -> None:
    """Print the agent graph as Mermaid text (no keys needed)."""
    text = mermaid()
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        console.print(Text(f"Wrote {out}"))
    else:
        print(text)


@app.command()
@friendly_errors
def doctor(
    live: Annotated[
        bool, typer.Option("--live", help="Also make one tiny call per LLM (uses free quota)")
    ] = False,
) -> None:
    """Check configuration (and, with --live, that each LLM answers)."""
    settings = _setup(use_llm_cache=False)  # a cached answer must never make a dead key look healthy
    table = Table(title=f"Talent Market Scout {__version__}")
    for column in ("Check", "Status", "Detail"):
        table.add_column(column, overflow="fold")

    def row(name: str, status: str, detail: str = "") -> None:
        style = {"ok": "green", "problem": "red", "info": "blue"}[status]
        table.add_row(name, Text(status, style=style), Text(detail))

    row("Python 3.12", "ok" if sys.version_info[:2] == (3, 12) else "problem", sys.version.split()[0])
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        row(".env file", "ok", str(env_file))
    else:
        row(".env file", "info", "not found; using environment variables only")
    for field in SECRET_FIELDS:
        if field == "langsmith_api_key" and not settings.langsmith_tracing:
            continue
        row(
            field.upper(),
            "ok" if settings.has(field) else "problem",
            "set" if settings.has(field) else "missing",
        )
    row("Jobs source", "info", settings.jobs_source)
    calls = CallCounter(settings.cache_dir / "adzuna_calls.json").read()
    today = datetime.now(UTC).date().isoformat()
    row(
        "Adzuna calls made here",
        "info",
        f"{calls.get('total', 0)} in total, {calls.get('by_day', {}).get(today, 0)} today "
        f"(budget per run: {settings.adzuna_max_calls_per_run}; Adzuna does not report what is left)",
    )
    recordings = OfflineSource(settings.offline_dir)
    row("Offline recordings", "info", recordings.name)
    most = max_postings_per_run(settings.run_policy())
    row("Most postings per run", "info", f"{most} ({math.ceil(most / settings.batch_size)} LLM batches)")
    row("LLM cache", "info", "on" if settings.llm_cache else "off")
    row("LangSmith tracing", "info", "on" if settings.langsmith_tracing else "off")

    if live:
        for model in build_llms(settings).unique_models():
            ok, detail = ping(model)
            row(f"LLM {model_name(model)}", "ok" if ok else "problem", detail)
    console.print(table)
