"""What each finished step decided, as plain lines: shared by the CLI and the web UI.

step_lines(node, update) turns one node's state update into (text, kind) pairs. kind is "info"
(what happened), "warn" (something the user should notice) or "note" (an assumption). The CLI
colours them; the web UI writes them under the step. Pure: no printing, no I/O.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from scout.models import BriefFrame, Funnel, HiringRequest, MarketStats, PostingReading, SearchPlan

Kind = Literal["info", "warn", "note"]
Line = tuple[str, Kind]


def titles_text(plan: SearchPlan) -> str:
    return " · ".join(f"{q.title}{'' if q.match == 'title' else ' (keywords)'}" for q in plan.queries)


def plan_line(plan: SearchPlan) -> str:
    return (
        f"{titles_text(plan)} | {plan.where} ({plan.scope}) | last {plan.max_days_old} days "
        f"| target {plan.target_postings} postings"
    )


def batch_total(funnel: Funnel | None, batch_size: int) -> int | None:
    """How many reading batches the run will have, once the postings are known."""
    distinct = (funnel.unique - funnel.reposts) if funnel else 0
    return math.ceil(distinct / batch_size) if distinct else None


def step_lines(node: str, update: Any, total_batches: int | None = None) -> list[Line]:
    if not isinstance(update, dict):
        return []
    if node == "analyse_batch":
        return _batch(update, total_batches)
    return _update(update)


def _update(update: dict[str, Any]) -> list[Line]:
    out: list[Line] = []
    request = update.get("request")
    if isinstance(request, HiringRequest):
        out.append(
            (
                f"Understood: {request.role} · {request.location} ({request.location_scope}), "
                f"{request.market.name} · seniority {request.seniority} · work mode {request.work_mode} "
                f"· {request.currency}",
                "info",
            )
        )
    plan = update.get("search_plan")
    if isinstance(plan, SearchPlan):
        out.append((f"Plan: {plan_line(plan)}", "info"))
    for attempt in update.get("search_attempts") or []:
        out.append(
            (
                f"Searched {attempt.source}, {attempt.where} ({attempt.scope}), "
                f"last {attempt.max_days_old} days: {attempt.new_postings} postings not seen before",
                "info",
            )
        )
        for query in attempt.queries:
            if query.skipped or query.error:
                detail = query.skipped or f"failed: {query.error}"
            else:
                detail = f"{query.fetched} of {query.total_matches} matches (pages {query.pages})"
            out.append((f"  {query.title}: {detail}", "info"))
    funnel = update.get("funnel")
    if update.get("search_attempts") and funnel is not None:
        distinct = funnel.unique - funnel.reposts
        reposts = f"{funnel.reposts} repost{'' if funnel.reposts == 1 else 's'}"
        out.append(
            (
                f"Postings so far: {distinct} distinct ({funnel.fetched} fetched, "
                f"{reposts}); {funnel.relevant_prescreen} match the job titles",
                "info",
            )
        )
    out += [(f"search problem: {error}", "warn") for error in update.get("fetch_errors") or []]
    market = update.get("market")
    if isinstance(market, MarketStats):
        out += _market(market)
    out += [(f"assumption: {a}", "note") for a in update.get("assumptions") or []]
    return out + _brief(update)


def _brief(update: dict[str, Any]) -> list[Line]:
    """The brief steps: what Python decided, which model wrote, and why a draft was rejected."""
    out: list[Line] = []
    frame = update.get("brief_frame")
    if isinstance(frame, BriefFrame):
        o = frame.outlook
        out.append(
            (
                f"Outlook: {o.label} ({o.confidence} confidence) · evidence {frame.evidence_status} "
                f"· {len(frame.facts)} facts for the LLM to choose from",
                "info",
            )
        )
        if frame.banner:
            out.append((frame.banner, "warn"))
    if "brief_writer" in update:
        if update.get("brief_writer"):
            attempt = update.get("brief_attempts", 1)
            out.append((f"Draft {attempt} written by {update['brief_writer']}", "info"))
        elif update.get("brief_failure"):
            out.append((update["brief_failure"], "warn"))
    if update.get("brief_valid") is False and update.get("validation_errors"):
        errors = update["validation_errors"]
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        out.append((f"Draft rejected: {'; '.join(errors[:3])}{more}", "warn"))
    if update.get("brief_source"):
        out.append((f"Brief ready (words: {update['brief_source']})", "info"))
    if "learned" in update:  # remember_preferences: what the Store keeps for the next run (D93)
        learned = update["learned"] or []
        text = ", ".join(learned) if learned else "nothing new"
        out.append((f"Remembered for your next runs: {text} (scout prefs to see or forget)", "note"))
    return out


def _batch(update: dict[str, Any], total: int | None) -> list[Line]:
    """One line per batch read: progress at scale, and which model did the reading (D68)."""
    number = (update.get("analysed_batches") or [0])[0] + 1
    label = f"batch {number} of {total}" if total else f"batch {number}"
    if update.get("unread_ids"):
        return [(f"{label}: could not read {len(update['unread_ids'])} postings (no valid answer)", "warn")]
    readings = update.get("readings") or []
    same = sum(PostingReading.model_validate(r).same_job for r in readings)
    model = (update.get("batch_models") or ["?"])[0]
    return [(f"Read {label}: {len(readings)} postings, {same} the same job ({model})", "info")]


def _market(market: MarketStats) -> list[Line]:
    lines = [
        f"Read {market.read} of {market.distinct} postings: {market.same_job} the same job, "
        f"{market.evidence} at the requested level",
        f"Skills named in {market.skills_named_in} of {market.evidence}: "
        + (", ".join(f"{s.name} ({s.postings})" for s in market.skills[:6]) or "none"),
    ]
    band = market.salary
    if band:
        lines.append(
            f"Salary from {band.disclosed} employer-disclosed figures: {band.low:,.0f} - {band.high:,.0f} "
            f"{band.currency} ({band.basis}), median {band.median:,.0f}, confidence {band.confidence}"
        )
    else:
        lines.append(f"Salary: {market.salary_disclosed} employer-disclosed figures, too few for a band")
    if len(market.read_by) > 1:  # a fallback model read some batches: say so
        lines.append("Batches read by: " + ", ".join(f"{m} ({n})" for m, n in sorted(market.read_by.items())))
    return [(line, "info") for line in lines]
