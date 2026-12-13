"""The search_jobs tool: the only tool the agent's LLM can call.

The planner LLM is bound to this tool, and its tool call IS the search plan
(D18). The tool's arguments are exactly what the model decides: which job
titles to search, and where. Python validates that call before anything
runs, and a ToolNode then executes exactly the validated call (Phase 7).

Everything the model must not choose is read from the run instead, through
ToolRuntime (injected by LangGraph, never shown to the model, verified):
the job source (live API or offline recordings) from the run context, and the
country, scope, date window and target from the validated request and plan
in state.
"""

from __future__ import annotations

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from scout.models import JobQuery

SEARCH_TOOL = "search_jobs"


@tool(SEARCH_TOOL, response_format="content_and_artifact", parse_docstring=True)
def search_jobs(queries: list[JobQuery], where: str, runtime: ToolRuntime) -> tuple[str, dict]:
    """Search recent job postings in one place, once per job title.

    Args:
        queries: Different job titles for the same job, the requested title first.
        where: Place name to search, e.g. "Bangalore", "Austin" or "Texas".
        runtime: Injected by LangGraph; not chosen by the model.
    """
    raise NotImplementedError("search_jobs is executed from Phase 7 (job sources)")
