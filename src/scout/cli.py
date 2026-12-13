"""Command-line interface: `scout run`, `scout resume`, `scout graph`, `scout doctor`.

The CLI owns everything human-facing (prompts, progress, files). The graph
stays UI-free, so a web UI can drive the same graph later.

Text that is not ours (the user's request, model output, error messages) is
always printed as rich.text.Text, never as Rich markup: a stray "[/x]" would
otherwise crash the output, and "[...]" parts would silently disappear.
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Callable
from functools import wraps
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from scout import __version__
from scout.config import REPO_ROOT, SECRET_FIELDS, Settings, load_settings
from scout.errors import ScoutError, ThreadNotFoundError
from scout.graph import build_graph, mermaid, open_checkpointer
from scout.llm import build_llms, enable_llm_cache, model_name, ping
from scout.log import configure_logging, scrub
from scout.models import RequestOverrides
from scout.state import ScoutContext, initial_state

# The longest legal path is about 22 steps. A low limit turns a routing bug into a fast,
# clear error instead of thousands of steps (LangGraph's default is far higher).
RECURSION_LIMIT = 50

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
    # Rich crash when output is redirected (verified). Runs before every command.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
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
        except KeyboardInterrupt:
            console.print(
                "\n[yellow]Stopped. Progress is saved; continue with `scout resume <thread>`.[/yellow]"
            )
            raise typer.Exit(130) from None
        except Exception as exc:  # a bug or an unexpected library error
            log.debug("Unexpected error", exc_info=exc)  # full traceback, redacted, at LOG_LEVEL=DEBUG
            _print_error(f"unexpected {type(exc).__name__}: {exc} (set LOG_LEVEL=DEBUG for details)")
            raise typer.Exit(1) from None

    return wrapper


def _setup(*, use_llm_cache: bool = True) -> Settings:
    settings = load_settings()
    configure_logging(settings.log_level, settings.secret_values())
    settings.export_tracing_env()
    if use_llm_cache and settings.llm_cache:
        enable_llm_cache(settings)
    return settings


def _context(settings: Settings) -> ScoutContext:
    # Context is not checkpointed: `run` and `resume` both rebuild it (verified requirement).
    # LLM clients are added in Phase 5 and the job source in Phase 7, when nodes need them.
    return ScoutContext(settings=settings)


def _config(settings: Settings, thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": settings.max_concurrency,  # parallel Send tasks, kept under free-tier limits
        "recursion_limit": RECURSION_LIMIT,
    }


def _stream(graph: Any, payload: Any, config: dict[str, Any], context: ScoutContext) -> None:
    """Run (or continue) the graph, printing each node as it finishes."""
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
            for node in data:
                if node.startswith("__"):  # __interrupt__ / __metadata__ are not nodes
                    continue
                note = " (restored from checkpoint)" if restored else ""
                console.print(Text.assemble(("  ✓ ", "green"), node, (note, "dim")))
        elif part["type"] == "custom":
            console.print(Text(f"    {part['data']}", style="dim"))


def _show_outcome(graph: Any, config: dict[str, Any], thread_id: str) -> None:
    snapshot = graph.get_state(config)
    if snapshot.interrupts:
        console.print(
            Panel(f"Paused for your input. Continue with: scout resume {thread_id}", title="Waiting")
        )
        return
    values = snapshot.values
    if values.get("abort_reason"):
        console.print(Panel(Text(values["abort_reason"]), title="Stopped", border_style="red"))
        return
    console.print()
    console.print(Markdown(values.get("brief_markdown", "")))
    console.print(f"\n[dim]thread {thread_id}[/dim]")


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
    console.print(Panel.fit(Text(request), title=f"New run · thread {thread_id}"))
    _stream(graph, initial_state(request, settings.run_policy(), overrides, yes), config, _context(settings))
    _show_outcome(graph, config, thread_id)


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
    if snapshot.interrupts:
        # Phase 5: show the saved questions and resume with Command(resume={interrupt_id: answers}).
        console.print("[yellow]This run is waiting for answers; answering arrives in Phase 5.[/yellow]")
        return
    if snapshot.next or snapshot.tasks:
        console.print(f"Continuing an interrupted run at: {', '.join(snapshot.next)}")
        _stream(graph, None, config, _context(settings))  # None = continue from the last checkpoint
    else:
        console.print("This run has already finished.")
    _show_outcome(graph, config, thread_id)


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
    row("LLM cache", "info", "on" if settings.llm_cache else "off")
    row("LangSmith tracing", "info", "on" if settings.langsmith_tracing else "off")

    if live:
        for model in build_llms(settings).unique_models():
            ok, detail = ping(model)
            row(f"LLM {model_name(model)}", "ok" if ok else "problem", detail)
    console.print(table)
