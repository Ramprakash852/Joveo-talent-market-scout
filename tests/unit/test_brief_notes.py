"""The run notes the brief node writes."""

from __future__ import annotations

from scout.analysis.framing import frame_brief
from scout.nodes.brief import _notes
from tests.unit.test_framing import POLICY, REQUEST, attempt, stats


def test_the_models_that_read_the_postings_are_named_with_their_batch_counts():
    market = stats(read_by={"flash-lite": 4, "gpt-oss-20b": 1})
    state = {"brief_frame": frame_brief(REQUEST, POLICY, market, None, [attempt()]).model_dump()}
    [line] = [n for n in _notes(state, market, "flash-lite", None) if n.startswith("Postings read by")]
    assert line == "Postings read by: flash-lite (4 batches), gpt-oss-20b (1 batch)"
