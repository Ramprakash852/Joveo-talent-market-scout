"""Copy a finished run into samples/: its brief (JSON and Markdown), its draft hiring plan and the
questions it asked.

Usage: python scripts/save_sample.py <thread> <folder> [transcript.txt]
Everything comes from the run's checkpoint and runs/<thread>/: nothing is written by hand.
"""

from __future__ import annotations

import shutil
import sys

from scout.config import REPO_ROOT, load_settings
from scout.graph import build_graph, open_checkpointer
from scout.models import QAPair, SearchPlan


def questions_md(values: dict) -> str:
    qa = [QAPair.model_validate(q) for q in values.get("qa_log", [])]
    plan = SearchPlan.model_validate(values["search_plan"])
    lines = [f"# Questions asked: {values['raw_request']}", ""]
    if not qa:
        lines += ["None: the request was clear enough to search.", ""]
    for n, pair in enumerate(qa, 1):
        lines += [f"{n}. **{pair.question}** (round {pair.round})"]
        if pair.options:
            lines += [f"   Options: {' · '.join(pair.options)} (default: {pair.default})"]
        lines += [f"   Answer used: {pair.answer}" + (" (the default)" if pair.used_default else ""), ""]
    review = "skipped (--yes)" if values.get("auto_approve_plan") else "shown, and approved by the user"
    lines += [
        "## Search plan",
        "",
        f"Plan review: {review}.",
        "",
        f"- Titles: {', '.join(plan.titles())}",
        f"- Where: {plan.where} ({plan.scope})",
        f"- Window: last {plan.max_days_old} days; target {plan.target_postings} postings",
        "",
        "## Assumptions recorded",
        "",
        *[f"- {a}" for a in dict.fromkeys(values.get("assumptions", []))],
    ]
    return "\n".join(lines) + "\n"


def main(thread: str, folder: str, transcript: str | None = None) -> int:
    settings = load_settings()
    values = (
        build_graph(open_checkpointer(settings.checkpoint_db))
        .get_state({"configurable": {"thread_id": thread}})
        .values
    )
    if not values.get("brief"):
        print(f"run {thread} has no brief")
        return 1
    target = REPO_ROOT / folder
    target.mkdir(parents=True, exist_ok=True)
    for name in ("brief.json", "brief.md", "hiring_plan.md"):
        shutil.copyfile(settings.runs_dir / thread / name, target / name)
    (target / "questions.md").write_text(questions_md(values), encoding="utf-8")
    if transcript:
        shutil.copyfile(transcript, target / "transcript.txt")
    print(f"saved {thread} to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
