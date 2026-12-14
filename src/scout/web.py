"""A minimal local web UI for the same agent (Streamlit). Start it with: scout web

Only a front end: it drives the same compiled graph, SQLite checkpointer and nodes as the CLI. It
starts a run, shows each step as it finishes, answers the two pauses with Command(resume=...) and
renders the finished brief. Runs on localhost only (no deployment: a public page would spend the
API keys' quota). Keys stay on the server side; the browser never sees them.
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command
from pydantic import ValidationError

from scout import web_support as ws
from scout.errors import ScoutError
from scout.log import scrub
from scout.memory import forget, remembered_lines
from scout.models import Brief, Funnel, RequestOverrides, SearchPlan
from scout.progress import batch_total, plan_line, step_lines
from scout.sources.adzuna import CallCounter
from scout.state import initial_state

SOURCES = {"offline": "Offline recordings (free, no API calls)", "adzuna": "Live Adzuna API (spends calls)"}
ICON = {"info": "", "warn": "⚠️ ", "note": "· "}


@st.cache_resource(show_spinner=False)
def _settings():
    return ws.load_base_settings()


@st.cache_resource(show_spinner=False)
def _graph(db_path: str):
    return ws.open_graph(_settings())


@st.cache_resource(show_spinner=False)
def _preferences(db_path: str):
    return ws.open_preferences(_settings())


@st.cache_resource(show_spinner=False)
def _context(source: str, cache_dir: str):
    return ws.make_context(_settings(), source)


def _sidebar(settings) -> str | None:
    """The data source (None until a live search is confirmed) and saved-run controls."""
    with st.sidebar:
        st.header("Talent Market Scout")
        source = st.radio("Job data", list(SOURCES), format_func=SOURCES.get, key="source")
        calls = CallCounter(settings.cache_dir / "adzuna_calls.json").read().get("total", 0)
        ready: str | None = source
        if source == "offline":
            saved = ws.saved_search_lines(settings.offline_dir)
            with st.expander(f"Searches saved for offline ({len(saved)})"):
                st.caption(
                    "Offline replays only the ads saved by these live searches. Any other role or place "
                    "finds just the saved ads that happen to match: run it live for the real market."
                )
                st.markdown("\n".join(f"- {ws.no_math(line)}" for line in saved) or "None saved yet.")
        if source == "adzuna":
            st.warning(
                f"Live searches spend Adzuna API calls: up to {settings.adzuna_max_calls_per_run} per run. "
                f"This machine has made {calls} so far."
            )
            if not st.checkbox("I understand: use the live Adzuna API", key="live_ok"):
                ready = None
        st.divider()
        store = _preferences(str(settings.preferences_db))
        remembered = remembered_lines(store)
        with st.expander(f"Remembered about you ({len(remembered)})"):
            st.caption("A LangGraph Store keeps these across runs; a request that says otherwise wins.")
            st.markdown("\n".join(f"- {ws.no_math(line)}" for line in remembered) or "Nothing yet.")
            if remembered and st.button("Forget them", key="forget"):
                forget(store)
                st.rerun()
        reopen = st.text_input("Open a saved run (thread id)", key="reopen")
        if st.button("Open", key="open") and reopen.strip():
            st.session_state.thread = reopen.strip()
        if st.button("New run", key="new"):
            st.session_state.pop("thread", None)
        st.caption("Every step is checkpointed: close this tab at a question and reopen the run by its id.")
    return ready


def _show_steps(steps: list[tuple[str, list[tuple[str, str]]]]) -> None:
    for node, lines in steps:
        st.markdown(f"✓ **{node}**")
        for text, kind in lines:
            st.caption(ws.no_math(f"{ICON[kind]}{text}"))


def _run(graph, payload: Any, thread: str, source: str | None) -> None:
    """Run or continue the graph until it pauses or ends, showing each step as it finishes."""
    if source is None:
        st.error("Confirm the live Adzuna API in the sidebar, or switch to offline recordings.")
        return
    settings = _settings()
    context = _context(source, str(settings.cache_dir))
    config = ws.run_config(settings, thread)
    steps = st.session_state.setdefault("steps", {}).setdefault(thread, [])
    funnel = (graph.get_state(config).values or {}).get("funnel")
    with st.status("Working…", expanded=True) as status:
        try:
            for part in graph.stream(
                payload, config, context=context, stream_mode="updates", version="v2", durability="sync"
            ):
                for node, update in part["data"].items():
                    if node.startswith("__"):
                        continue
                    if isinstance(update, dict) and isinstance(update.get("funnel"), Funnel):
                        funnel = update["funnel"]
                    lines = step_lines(node, update, batch_total(funnel, context.settings.batch_size))
                    steps.append((node, lines))
                    _show_steps([(node, lines)])
        except ScoutError as exc:  # an outage or quota: the checkpoint is saved, so it can continue
            status.update(label="Stopped", state="error")
            st.error(scrub(str(exc)) + " Progress is saved: press Continue to resume.")
            return
        status.update(label="Done for now", state="complete", expanded=False)
    st.rerun()


def _start(graph, source: str | None) -> None:
    with st.form("start"):
        request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore", key="request")
        a, b, c = st.columns(3)
        seniority = a.selectbox("Seniority", ["any", "entry", "mid", "senior", "lead"], key="seniority")
        work_mode = b.selectbox("Work mode", ["any", "onsite", "hybrid", "remote"], key="work_mode")
        currency = c.text_input("Currency (optional)", placeholder="e.g. USD", key="currency")
        skip = st.checkbox("Skip the plan review", key="skip_review")
        go = st.form_submit_button("Start", type="primary")
    if not go:
        return
    if not request.strip():
        st.error("Type a role and a place, e.g. Data Analyst, Bangalore.")
        return
    try:
        overrides = RequestOverrides(
            seniority=None if seniority == "any" else seniority,
            work_mode=None if work_mode == "any" else work_mode,
            currency=currency.strip().upper() or None,
        )
    except ValidationError:
        st.error("Currency must be the code of a covered market, e.g. USD, GBP, EUR or INR.")
        return
    thread = uuid.uuid4().hex[:12]
    st.session_state.thread = thread
    _run(graph, initial_state(request, _settings().run_policy(), overrides, skip), thread, source)


def _clarify(graph, pending, thread: str, source: str | None) -> None:
    payload = pending.value
    questions = payload.get("questions", [])
    st.subheader(f"I need {len(questions)} detail(s) before searching")
    if payload.get("final"):
        st.caption("Last round: an unclear answer falls back to the default.")
    with st.form(f"clarify-{pending.id}"):
        picks, others = {}, {}
        for n, question in enumerate(questions, 1):
            options = list(question.get("options") or [])
            if options:
                picks[question["id"]] = st.radio(
                    f"{n}. {question['text']}",
                    [*options, ws.OTHER],
                    index=ws.default_option(question),
                    key=f"pick-{pending.id}-{question['id']}",
                )
                others[question["id"]] = st.text_input(
                    "Your own answer (with 'Other')", key=f"other-{pending.id}-{question['id']}"
                )
            else:
                hint = f"Leave empty for: {question['default']}" if question.get("default") else ""
                others[question["id"]] = st.text_input(
                    f"{n}. {question['text']}", placeholder=hint, key=f"other-{pending.id}-{question['id']}"
                )
        answered = st.form_submit_button("Continue", type="primary")
    if answered:
        resume = {pending.id: ws.clarification_answers(questions, picks, others)}
        _run(graph, Command(resume=resume), thread, source)


def _review(graph, pending, thread: str, source: str | None) -> None:
    plan = SearchPlan.model_validate(pending.value["plan"])
    st.subheader("Search plan: review before any search")
    st.caption(plan_line(plan))
    windows = sorted({*ws.WINDOWS, plan.max_days_old})
    with st.form(f"review-{pending.id}"):
        titles = st.text_input(
            f"Job titles, comma-separated (up to {pending.value.get('max_titles', 3)})",
            value=", ".join(plan.titles()),
            key=f"titles-{pending.id}",
        )
        a, b, c = st.columns(3)
        where = a.text_input("Where", value=plan.where, key=f"where-{pending.id}")
        scopes = ["city", "region", "country"]
        scope = b.selectbox("Scope", scopes, index=scopes.index(plan.scope), key=f"scope-{pending.id}")
        days = c.selectbox(
            "Window (days)", windows, index=windows.index(plan.max_days_old), key=f"days-{pending.id}"
        )
        approved = st.form_submit_button("Search with this plan", type="primary")
    if approved:
        resume = {pending.id: ws.plan_edits(plan, titles, where, scope, days)}
        _run(graph, Command(resume=resume), thread, source)


def _outcome(values: dict[str, Any], thread: str) -> None:
    stopped = values.get("abort_reason") or (None if values.get("request") else "No validated request.")
    if stopped:
        st.error(f"Stopped: {stopped}")
        return
    brief = values.get("brief")
    markdown = values.get("brief_markdown", "")
    if not isinstance(brief, Brief):
        st.markdown(ws.no_math(markdown))
        return
    if brief.banner:
        st.warning(brief.banner)
    body, notes = ws.brief_sections(markdown)
    tabs = st.tabs(["Brief", f"Evidence ({len(brief.evidence)})", "Run notes", "JSON"])
    with tabs[0]:
        st.markdown(ws.no_math(body))
    with tabs[1]:
        st.dataframe(
            ws.evidence_rows(brief),
            hide_index=True,
            column_config={"Link": st.column_config.LinkColumn("Link", display_text="ad")},
        )
    with tabs[2]:
        st.markdown(ws.no_math(notes))
    with tabs[3]:
        st.json(brief.model_dump(mode="json"), expanded=False)
    a, b = st.columns(2)
    a.download_button(
        "Download brief.json", brief.model_dump_json(indent=2), f"brief-{thread}.json", key="dl_json"
    )
    b.download_button("Download brief.md", markdown, f"brief-{thread}.md", key="dl_md")


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    settings = _settings()
    source = _sidebar(settings)
    graph = _graph(str(settings.checkpoint_db))
    st.title("Talent Market Scout")
    thread = st.session_state.get("thread")
    if not thread:
        st.caption("A hiring request in, an evidence-backed talent market brief out.")
        _start(graph, source)
        return
    st.caption(f"Run `{thread}`")
    snapshot = graph.get_state(ws.run_config(settings, thread))
    if snapshot.created_at is None:
        st.error(f"No saved run with thread id {thread!r}.")
        return
    steps = st.session_state.get("steps", {}).get(thread)
    if steps:
        with st.expander("What the agent did", expanded=False):
            _show_steps(steps)
    if snapshot.interrupts:
        pending = snapshot.interrupts[0]
        if pending.value.get("kind") == "clarification":
            _clarify(graph, pending, thread, source)
        else:
            _review(graph, pending, thread, source)
    elif snapshot.next:
        st.info(f"This run stopped at {', '.join(snapshot.next)}. Its progress is saved.")
        if st.button("Continue", type="primary", key="continue"):
            _run(graph, None, thread, source)
    else:
        _outcome(snapshot.values, thread)


main()
