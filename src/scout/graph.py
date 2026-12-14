"""Builds the LangGraph StateGraph: nodes, edges and the checkpointer.

The wiring in build_builder() is the architecture (docs/DECISIONS.md): the nodes, and the routing
functions that make each decision (clarify or skip, enough postings or broaden, and no evidence: no
LLM call for the brief).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from scout.models import STATE_MODELS
from scout.nodes import analyse, brief, clarify, remember, search
from scout.routing import (
    route_after_assess,
    route_after_collect,
    route_after_frame,
    route_after_plan,
    route_after_validate,
)
from scout.state import ScoutContext, ScoutState
from scout.tools import search_tool_node

NODES = {
    "assess_request": clarify.assess_request,
    "ask_user": clarify.ask_user,
    "plan_search": search.plan_search,
    "review_plan": search.review_plan,
    "fetch_postings": search_tool_node(),  # a ToolNode running the approved search_jobs call
    "collect_postings": search.collect_postings,
    "broaden_search": search.broaden_search,
    "analyse_batch": analyse.analyse_batch,
    "aggregate_market": analyse.aggregate_market,
    "frame_brief": brief.frame_brief,
    "write_brief": brief.write_brief,
    "validate_brief": brief.validate_brief,
    "render_brief": brief.render_brief,
    "remember_preferences": remember.remember_preferences,  # long-term memory (LangGraph Store, D93)
}


def build_builder() -> StateGraph:
    builder = StateGraph(ScoutState, context_schema=ScoutContext)
    for name, node in NODES.items():
        builder.add_node(name, node)

    builder.add_edge(START, "assess_request")
    # Decision 1: clear request -> plan; unclear -> pause and ask; unsupported -> stop.
    builder.add_conditional_edges("assess_request", route_after_assess, ["ask_user", "plan_search", END])
    builder.add_edge("ask_user", "assess_request")  # answers are always re-assessed
    builder.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "fetch_postings"])
    builder.add_edge("review_plan", "fetch_postings")
    builder.add_edge("fetch_postings", "collect_postings")
    # Decision 2: too few postings -> broaden (at most twice); otherwise fan out the analysis.
    builder.add_conditional_edges(
        "collect_postings", route_after_collect, ["broaden_search", "analyse_batch", "aggregate_market"]
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "aggregate_market")  # runs once, after every Send task
    builder.add_edge("aggregate_market", "frame_brief")
    # No postings for the job: render the template brief without calling the LLM.
    builder.add_conditional_edges("frame_brief", route_after_frame, ["write_brief", "render_brief"])
    builder.add_edge("write_brief", "validate_brief")
    builder.add_conditional_edges("validate_brief", route_after_validate, ["write_brief", "render_brief"])
    builder.add_edge("render_brief", "remember_preferences")
    builder.add_edge("remember_preferences", END)
    return builder


def open_checkpointer(db_path: Path) -> SqliteSaver:
    """A SQLite checkpointer, so a paused run survives a process restart.

    check_same_thread=False is required: LangGraph writes checkpoints from a
    background thread (verified). The serializer allow-list names every model
    kept in state; a model missing from it would come back as a plain dict
    after a reload (verified), which a test guards against.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)  # sqlite3 does not create folders
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=list(STATE_MODELS)))


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
    """The checkpointer remembers one run (its thread); the store remembers the user across runs."""
    return build_builder().compile(checkpointer=checkpointer, store=store)


def mermaid() -> str:
    """The graph as Mermaid text (offline; GitHub renders it in the README)."""
    return build_graph().get_graph().draw_mermaid()
