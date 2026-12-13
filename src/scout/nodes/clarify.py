"""Intake and clarification nodes.

Phase 5 replaces these stubs: assess_request becomes an LLM parse plus
deterministic validation, and ask_user becomes the interrupt() pause.
"""

from __future__ import annotations

from scout.state import ScoutState


def assess_request(state: ScoutState) -> dict:
    """STUB: treats every request as clear."""
    return {"needs_clarification": False}


def ask_user(state: ScoutState) -> dict:
    """STUB: counts the round. Phase 5 turns this into the human-in-the-loop pause."""
    return {"clarification_rounds": state.get("clarification_rounds", 0) + 1}
