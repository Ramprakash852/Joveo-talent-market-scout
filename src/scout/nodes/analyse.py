"""Analysis nodes: per-batch LLM reading (fanned out with Send) and aggregation.

Phases 9-10 replace these stubs.
"""

from __future__ import annotations

from typing import Any

from scout.state import ScoutState


def analyse_batch(payload: dict[str, Any]) -> dict:
    """STUB: receives ONE batch (the Send payload, not the whole state) and records its id."""
    return {"analysed_batches": [payload["batch_id"]]}


def aggregate_market(state: ScoutState) -> dict:
    """STUB: Phase 9 computes every number here, in Python, with evidence ids."""
    return {}
