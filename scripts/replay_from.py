"""Re-run a finished run from one of its earlier steps with the current code (LangGraph time travel).

Usage: python scripts/replay_from.py <thread> <node>      e.g. ... a0d37860dd8a fetch_postings

Forks the thread at the checkpoint saved just before <node> first ran, and continues from there.
Job pages this run already fetched are replayed from its own recordings (D53: no paid call twice);
LLM answers come from the development cache wherever the prompt is unchanged. The fork becomes the
thread's latest state, so `scout resume` and `scout evidence` show the new brief.
"""

from __future__ import annotations

import sys

from rich.text import Text

from scout.cli import _config, _context, _setup, _show_outcome, _stream, console
from scout.graph import build_graph, open_checkpointer


def main(thread: str, node: str) -> int:
    settings = _setup()
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    config = _config(settings, thread)
    before = [s for s in graph.get_state_history(config) if s.next == (node,)]
    if not before:
        console.print(Text(f"Run {thread} never stopped before {node}.", style="red"))
        return 1
    fork = before[-1]  # history is newest first: the last match is the first time it was about to run
    console.print(
        Text(
            f"Replaying run {thread} from {node} (checkpoint {fork.config['configurable']['checkpoint_id']})"
        )
    )
    _stream(graph, None, {**config, "configurable": fork.config["configurable"]}, _context(settings))
    _show_outcome(graph, config, thread, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
