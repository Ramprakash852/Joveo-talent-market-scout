"""Brief nodes: draft (LLM), validate (Python), render (Python).

Phases 11-12 replace these stubs.
"""

from __future__ import annotations

from scout.models import Funnel
from scout.state import ScoutState


def write_brief(state: ScoutState) -> dict:
    """STUB: counts the attempt. Phase 11 drafts the narrative with structured output."""
    return {"brief_attempts": state.get("brief_attempts", 0) + 1}


def validate_brief(state: ScoutState) -> dict:
    """STUB: always valid. Phase 12 checks every placeholder and number."""
    return {"brief_valid": True, "validation_errors": []}


def render_brief(state: ScoutState) -> dict:
    """STUB: a placeholder brief showing what the skeleton did."""
    funnel = state.get("funnel") or Funnel()
    broadened = state.get("broaden_count", 0)
    markdown = "\n".join(
        [
            "# Talent market brief (walking skeleton)",
            "",
            f"- **Request:** {state.get('raw_request', '')}",
            f"- **Search attempts:** {1 + broadened} (broadened {broadened} times)",
            f"- **Postings matching the job titles:** {funnel.relevant_prescreen}",
            "",
            "_Phase 4 skeleton: every node and edge is wired; real logic arrives phase by phase._",
        ]
    )
    return {"brief_markdown": markdown, "brief_source": "skeleton"}
