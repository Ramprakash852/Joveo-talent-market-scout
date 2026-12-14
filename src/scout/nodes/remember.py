"""remember_preferences: the last node, where long-term memory is written (D93).

A run that produced a brief teaches the LangGraph Store what its user stated: the --currency and
--work-mode choices, and the country of the market searched. Nothing else, and never the LLM's
reading of the request. The Store reaches the node through runtime.store (the graph is compiled
with store=...); without a Store (tests, `scout graph`) the node does nothing.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from scout.memory import learn
from scout.models import HiringRequest, RequestOverrides
from scout.state import ScoutContext, ScoutState


def remember_preferences(state: ScoutState, config: RunnableConfig, runtime: Runtime[ScoutContext]) -> dict:
    request = HiringRequest.model_validate(state["request"])
    overrides = RequestOverrides.model_validate(state.get("overrides") or RequestOverrides())
    run_id = config.get("configurable", {}).get("thread_id") or "unknown"  # which run taught it
    return {"learned": learn(runtime.store, request, overrides, run_id, runtime.context.user_id)}
