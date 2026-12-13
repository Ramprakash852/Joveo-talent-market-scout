"""The brief's words (Phase 11): check the LLM's draft, fill in Python's numbers, render Markdown.

check_draft     every rule the draft must follow; the problems go back to the LLM once (D74)
template_draft  Python's own wording of the same facts: the brief when the LLM cannot write one
compose         draft + frame -> Brief (the JSON). Confidence, posting counts and ids come from
                the facts, never from the LLM
to_markdown     the readable brief

Placeholders are filled by a regex lookup, never str.format: model text must not reach Python's
format machinery ("{0.__class__}" is simply an unknown placeholder here).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from scout.analysis.framing import money
from scout.models import (
    Brief,
    BriefDraft,
    BriefFrame,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketStats,
    Recommendations,
    RunNotes,
    SearchAttempt,
)

PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)\}")
_DIGIT = re.compile(r"\d")
# Number words a model could use to slip in a number Python did not compute. "one" is allowed:
# "one of the largest employers" is not a figure.
_NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|"
    r"thousands?|millions?|billions?|lakhs?|crores?|dozens?|half|halves|thirds?|quarters?|percent|"
    r"per cent)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
MAX_INSIGHTS = 6
MAX_SUMMARY_CHARS = 700
MAX_INSIGHT_CHARS = 400
MAX_REASON_CHARS = 300


def sentences(text: str) -> int:
    text = text.strip()
    return len(_SENTENCE_END.findall(text)) or (1 if text else 0)


def fill(text: str, values: dict[str, str]) -> str:
    """Replace each {placeholder} with Python's value (an unknown one is left as written)."""
    return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def all_values(frame: BriefFrame) -> dict[str, str]:
    values = dict(frame.general)
    for fact in frame.facts:
        values |= fact.values
    return values | frame.outlook.values


def matching_option(title: str, options: Sequence[str]) -> str | None:
    """The option the model meant, ignoring case and spacing; None if it is not an option."""
    wanted = " ".join(title.split()).casefold()
    return next((o for o in options if " ".join(o.split()).casefold() == wanted), None)


def _text_problems(where: str, text: str, allowed: set[str]) -> list[str]:
    problems = []
    unknown = sorted(set(PLACEHOLDER.findall(text)) - allowed)
    if unknown:
        names = ", ".join("{" + u + "}" for u in unknown)
        problems.append(f"{where}: unknown placeholders {names}; allowed here: {sorted(allowed)}")
    bare = PLACEHOLDER.sub(" ", text)
    if "{" in bare or "}" in bare:
        problems.append(f"{where}: a curly brace that is not a placeholder such as {{evidence}}")
    if _DIGIT.search(bare):
        problems.append(f"{where}: digits outside placeholders; write every number as its placeholder")
    words = sorted({w.lower() for w in _NUMBER_WORDS.findall(bare)})
    if words:
        problems.append(f"{where}: number words ({', '.join(words)}); use a placeholder or no number")
    return problems


def check_draft(draft: BriefDraft, frame: BriefFrame) -> list[str]:
    """Every rule of the draft, as messages the LLM can act on. Empty means valid."""
    facts = {f.id: f for f in frame.facts}
    general = set(frame.general)
    problems = _text_problems("summary", draft.summary, set(all_values(frame)))
    count = sentences(draft.summary)
    if not 2 <= count <= 3:
        problems.append(f"summary: {count} sentences; write 2-3")
    if len(draft.summary) > MAX_SUMMARY_CHARS:
        problems.append(f"summary: {len(draft.summary)} characters; keep it under {MAX_SUMMARY_CHARS}")

    fewest = min(3, len(facts))
    if not fewest <= len(draft.insights) <= MAX_INSIGHTS:
        problems.append(f"insights: {len(draft.insights)} given; give {fewest}-{MAX_INSIGHTS}")
    used: set[str] = set()
    for i, insight in enumerate(draft.insights, 1):
        fact = facts.get(insight.fact)
        if fact is None:
            problems.append(f"insight {i}: unknown fact id {insight.fact!r}; use one of {sorted(facts)}")
            continue
        if insight.fact in used:
            problems.append(f"insight {i}: fact {insight.fact!r} is already used by another insight")
        used.add(insight.fact)
        where = f"insight {i} ({insight.fact})"
        problems += _text_problems(where, insight.text, general | set(fact.values))
        if sentences(insight.text) > 2 or len(insight.text) > MAX_INSIGHT_CHARS:
            problems.append(f"{where}: keep it to one or two short sentences")

    if matching_option(draft.job_title, frame.title_options) is None:
        problems.append(f"job_title: {draft.job_title!r} is not one of the options {frame.title_options}")

    problems += _text_problems("outlook_reason", draft.outlook_reason, general | set(frame.outlook.values))
    if sentences(draft.outlook_reason) != 1 or len(draft.outlook_reason) > MAX_REASON_CHARS:
        problems.append("outlook_reason: write exactly one short sentence")
    return problems


def template_draft(frame: BriefFrame) -> BriefDraft:
    """Python's own wording of the same facts (always passes check_draft: a test keeps it so)."""
    return BriefDraft(
        summary=frame.summary,
        insights=[InsightDraft(fact=f.id, text=f.statement) for f in frame.facts[:MAX_INSIGHTS]],
        job_title=frame.title_options[0],
        outlook_reason=frame.outlook.reason,
    )


def _salary_text(frame: BriefFrame, market: MarketStats, values: dict[str, str]) -> str:
    pay = next((f for f in frame.facts if f.id == "pay"), None)
    band = market.salary
    if band is None or pay is None:
        return fill(pay.statement, values) if pay else "No postings, so no salary data."
    basis = "middle 50%" if band.basis == "p25-p75" else "full range"
    return (
        f"{money(band.low, band.currency)} to {money(band.high, band.currency)} a year "
        f"({basis} of {band.disclosed} employer-disclosed salaries; median "
        f"{money(band.median, band.currency)}). Confidence: {pay.confidence} ({pay.basis})."
    )


def compose(
    *,
    request: HiringRequest,
    frame: BriefFrame,
    draft: BriefDraft,
    written_by: str,
    market: MarketStats,
    notes: RunNotes,
    generated_at,
) -> Brief:
    """The final brief. The LLM's words, with Python's numbers, confidence, counts and ids."""
    values = all_values(frame)
    facts = {f.id: f for f in frame.facts}
    insights = [
        Insight(
            topic=facts[d.fact].topic,
            text=fill(d.text, values),
            confidence=facts[d.fact].confidence,
            postings=facts[d.fact].postings,
            basis=facts[d.fact].basis,
            evidence_ids=facts[d.fact].ids,
        )
        for d in draft.insights
        if d.fact in facts
    ]
    outlook = frame.outlook
    return Brief(
        request=request,
        generated_at=generated_at,
        evidence_status=frame.evidence_status,
        banner=frame.banner,
        summary=fill(draft.summary, values),
        insights=insights,
        recommendations=Recommendations(
            job_title=matching_option(draft.job_title, frame.title_options) or frame.title_options[0],
            salary_band=market.salary,
            salary_text=_salary_text(frame, market, values),
            lead_skills=[c.name for c in frame.lead_skills],
            skills_text=frame.skills_note,
        ),
        hiring_outlook=HiringOutlook(
            label=outlook.label,
            reason=fill(draft.outlook_reason, values),
            confidence=outlook.confidence,
            signals=outlook.values,
            rule_steps=outlook.steps,
        ),
        run_notes=notes,
        written_by=written_by,
        market=market,
    )


# --- Markdown -------------------------------------------------------------------------------
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~])")


def md(text: str) -> str:
    """Text that is not ours (postings, model output) shown literally: no links, no markup."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _search_line(i: int, attempt: SearchAttempt) -> str:
    parts = []
    for q in attempt.queries:
        if q.error:
            parts.append(f"{q.title}: failed ({q.error})")
        elif q.skipped:
            parts.append(f"{q.title}: skipped ({q.skipped})")
        else:
            parts.append(
                f"{q.title}: {q.fetched} of {q.total_matches if q.total_matches is not None else '?'}"
            )
    return (
        f"Search {i}: {attempt.where} ({attempt.scope}), last {attempt.max_days_old} days, "
        f"{attempt.source}. {'; '.join(parts)}. {attempt.new_postings} new postings; "
        f"{attempt.relevant_after} matching the titles so far."
    )


def to_markdown(brief: Brief) -> str:
    r = brief.request
    level = "" if r.seniority == "any" else f" · {r.seniority}"
    mode = "" if r.work_mode == "any" else f" · {r.work_mode}"
    out = [
        f"# Talent market brief: {md(r.role)} in {md(r.location)}, {md(r.market.name)}",
        "",
        f"_{brief.generated_at:%Y-%m-%d}{md(level)}{md(mode)} · salaries in {r.market.currency} · "
        f"{brief.run_notes.postings_analysed} postings read · words by {md(brief.written_by)}; "
        "every number computed in Python from the postings_",
        "",
    ]
    if brief.banner:
        out += [f"> **{md(brief.banner)}**", ""]
    out += ["## Summary", "", md(brief.summary), ""]

    o = brief.hiring_outlook
    out += [
        f"## Hiring outlook: {o.label}",
        "",
        md(o.reason),
        "",
        f"_Confidence: {o.confidence}. How the rule chose it:_",
        "",
    ]
    out += [f"- {md(step)}" for step in o.rule_steps] + [""]

    out += ["## Insights", ""]
    if not brief.insights:
        out += ["No findings: there were no postings for this job.", ""]
    for i, insight in enumerate(brief.insights, 1):
        out += [
            f"{i}. {md(insight.text)}  ",
            f"   _{md(insight.topic)} · **{insight.confidence}** confidence · {md(insight.basis)}_",
        ]
    out.append("")

    rec = brief.recommendations
    skills = ", ".join(md(s) for s in rec.lead_skills) or "no evidence-based list"
    out += [
        "## Recommendations",
        "",
        f"- **Job title:** {md(rec.job_title)}",
        f"- **Salary band:** {md(rec.salary_text)}",
        f"- **Lead the job description with:** {skills} ({md(rec.skills_text)})",
        "",
    ]

    notes = brief.run_notes
    out += ["## Run notes", "", "**Questions asked**", ""]
    if notes.questions:
        for qa in notes.questions:
            used = " (the default)" if qa.used_default else ""
            out.append(f"- {md(qa.question)} → {md(qa.answer)}{used}")
    else:
        out.append("- None: the request was clear enough to search.")
    out += ["", "**Searches**", ""]
    out += [f"- {md(_search_line(i, a))}" for i, a in enumerate(notes.searches, 1)] or ["- No search ran."]
    f = notes.funnel
    out += [
        "",
        "**Postings**",
        "",
        f"- {f.fetched} fetched, {f.unique} unique, {f.reposts} reposts left out; "
        f"{notes.postings_analysed} read by the LLM ({notes.postings_not_read} could not be read); "
        f"{brief.market.same_job} the same job; {brief.market.evidence} at the requested level "
        "(the evidence).",
        "",
        "**Assumptions**",
        "",
    ]
    out += [f"- {md(a)}" for a in notes.assumptions] or ["- None."]
    out += ["", "**Notes**", ""]
    out += [f"- {md(n)}" for n in notes.notes] or ["- None."]
    return "\n".join(out) + "\n"
