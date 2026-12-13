"""Live evaluation of the search planner on the real model.

For each validated request, the planner LLM is asked to call search_jobs. We record
its RAW tool call and the plan after Python's guardrails. A case counts as clean only
if the guardrails changed nothing at all: same titles in the same order, all matched on
the title, and the same place. Every correction (noted or silent) counts against the
model. Titles are shown so a human can judge whether the variants name the same job.

Usage (needs GEMINI_API_KEY and/or GROQ_API_KEY in .env; one LLM call per case):
    python evals/plan_eval.py
Writes docs/evals/plan.md.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, datetime

from rich.console import Console
from rich.table import Table

from scout.config import REPO_ROOT, load_settings
from scout.llm import build_llms, enable_llm_cache
from scout.log import configure_logging
from scout.models import HiringRequest
from scout.nodes.search import check_plan_call, validate_plan
from scout.prompts import plan_messages
from scout.tools import SEARCH_TOOL, search_jobs


def req(role, location, country, currency, scope="city", seniority="any", work_mode="any") -> HiringRequest:
    return HiringRequest(
        role=role,
        location=location,
        location_scope=scope,
        country_code=country,
        currency=currency,
        seniority=seniority,
        work_mode=work_mode,
    )


REQUESTS = [
    req("Data Analyst", "Bangalore", "in", "INR"),
    req("Backend Engineer", "Austin", "us", "USD", seniority="senior"),
    req("Registered Nurse", "Sydney", "au", "AUD"),
    req("Software Engineer", "Texas", "us", "USD", scope="region"),
    req("Python Developer", "Germany", "de", "EUR", scope="country", work_mode="remote"),
    req("Electrician", "Toronto", "ca", "CAD"),
    req("Marketing Manager", "London", "gb", "GBP"),
    req("Accountant", "Mumbai", "in", "INR"),
    # Cases the prompt does not hint at:
    req("Junior Doctor", "London", "gb", "GBP"),  # the role itself carries a level word
    req("C++ Developer", "Berlin", "de", "EUR"),  # symbols in the title
    req("Data Engineer", "India", "in", "INR", scope="country"),  # must not narrow to a city
    req("Nurse", "Manchester", "gb", "GBP"),  # a broad but single job market
]


def main() -> int:
    settings = load_settings()
    configure_logging("WARNING", settings.secret_values())
    if settings.llm_cache:
        enable_llm_cache(settings)
    llms = build_llms(settings)
    policy = settings.run_policy()
    console = Console()

    rows, clean = [], 0
    for request in REQUESTS:
        message = llms.plan.invoke_tools(plan_messages(request, policy), [search_jobs], check=check_plan_call)
        calls = [c["args"] for c in message.tool_calls if c["name"] == SEARCH_TOOL]
        raw_queries = [(q["title"], q.get("match")) for c in calls for q in c.get("queries", [])]
        raw_where = ", ".join(dict.fromkeys(str(c.get("where")) for c in calls))
        plan, notes = validate_plan(calls, request, policy)
        changed = []
        if [t for t, _ in raw_queries] != plan.titles():
            changed.append("titles")
        if any(match != "title" for _, match in raw_queries):
            changed.append("match")
        if raw_where != plan.where:
            changed.append("place")
        ok = not notes and not changed
        clean += ok
        rows.append((request, len(calls), raw_queries, raw_where, plan, notes, changed, ok))

    table = Table(title=f"Planner: {clean}/{len(REQUESTS)} raw calls needed no correction at all")
    for column in ("Request", "Model's raw call", "Final plan", "Corrections", "OK"):
        table.add_column(column, overflow="fold")
    for request, n_calls, raw_queries, raw_where, plan, notes, changed, ok in rows:
        raw = " · ".join(f"{t}{'' if m == 'title' else f' ({m})'}" for t, m in raw_queries)
        table.add_row(
            f"{request.role} · {request.location} ({request.location_scope})",
            f"{raw} | where={raw_where} | {n_calls} call(s)",
            f"{' · '.join(plan.titles())} | {plan.where}",
            "; ".join(notes + ([f"changed: {', '.join(changed)}"] if changed and not notes else []))
            or "none",
            "✓" if ok else "✗",
        )
    console.print(table)
    answered = Counter(llms.plan.answered_by)
    console.print(f"Answered by: {dict(answered)}")
    _write_report(rows, clean, answered)
    return 0


def _write_report(rows, clean: int, answered: Counter) -> None:
    lines = [
        "# Planner evaluation",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. Calls answered by: "
        + ", ".join(f"`{m}` ×{n}" for m, n in answered.items())
        + ".",
        "",
        f"**{clean}/{len(rows)}** raw tool calls needed no correction at all. A case is clean only if "
        "the guardrails changed nothing: same titles in the same order, all matched on the title, and "
        "the same place. Silent changes count too. The last four requests are not hinted at by the prompt.",
        "",
        "| Request | Model's raw call | Final plan | Corrections | OK |",
        "|---|---|---|---|---|",
    ]
    for request, n_calls, raw_queries, raw_where, plan, notes, changed, ok in rows:
        raw = " · ".join(f"{t}{'' if m == 'title' else f' ({m})'}" for t, m in raw_queries)
        corrections = "; ".join(notes + ([f"changed: {', '.join(changed)}"] if changed and not notes else []))
        lines.append(
            f"| {request.role} · {request.location} ({request.location_scope}, "
            f"seniority {request.seniority}, {request.work_mode}) "
            f"| {raw} / where={raw_where} / {n_calls} call(s) "
            f"| {' · '.join(plan.titles())} / {plan.where} | {corrections or 'none'} | {'✓' if ok else '✗'} |"
        )
    target = REPO_ROOT / "docs" / "evals" / "plan.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
