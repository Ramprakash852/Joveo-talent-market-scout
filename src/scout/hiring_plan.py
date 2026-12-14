"""A draft hiring plan from a finished brief: the next step after research (D94).

Joveo's own recruiting agent starts each role from a hiring plan that the user approves: a title,
a screening bar of must-haves and nice-to-haves, and so on. The brief already holds the market
evidence such a plan needs. This module rearranges it into that shape: pure Python, no LLM and no
new figure. Every line restates a figure of the brief (all audited) and names the postings behind
it. It is a draft for a person to check and edit before use, and says so.

It is a view of the brief, like its Markdown, not a step of the graph: an old saved run gets a plan
too, and the plan can never disagree with the brief it comes from.
"""

from __future__ import annotations

from collections.abc import Sequence

from scout.analysis.framing import employers_naming, money, number, percent
from scout.analysis.fx import about
from scout.analysis.market import is_broad_area
from scout.models import Brief, Count, HiringPlan, PlanItem
from scout.report import CITE_UP_TO, md, place_and_country

MAX_MUST_HAVES = 4  # a screening bar works best with three or four must-haves
MAX_NICE_TO_HAVES = 4
# The assessment's definitions of each outlook label, and what follows for the plan.
OUTLOOK = {
    "Favourable": (
        "plenty of talent relative to demand; standard pay is competitive",
        "A standard ad at the market's usual pay should be enough.",
    ),
    "Competitive": (
        "many employers chasing the same profile; pay and ad quality matter",
        "Pay at or above the median and make the ad stand out: lead with the must-haves below.",
    ),
    "Hard to fill": (
        "scarce talent or high demand; expect long time-to-hire or premium pay",
        "Budget above the median, start sourcing early and plan for a longer time-to-hire.",
    ),
}


def _cite(ids: Sequence[str], refs: dict[str, str], evidence: list[str]) -> str:
    cited = sorted({refs[i] for i in ids if i in refs}, key=lambda r: int(r[1:]))
    if not cited:
        return ""
    if cited == evidence:
        return f"all {len(cited)} evidence postings ({cited[0]}-{cited[-1]})"
    if len(cited) <= CITE_UP_TO:
        return ", ".join(cited)
    return f"{len(cited)} postings ({', '.join(cited[:CITE_UP_TO])}, ...)"


def _plural(n: int, word: str) -> str:
    return f"{number(n)} {word}{'' if n == 1 else 's'}"


def _skill(count: Count, refs: dict[str, str], evidence: list[str]) -> PlanItem:
    by = f" by {_plural(count.employers, 'employer')}" if count.employers is not None else ""
    area = " (broad area)" if is_broad_area(count.name) else ""
    return PlanItem(
        text=f"{count.name}{area}: named in {_plural(count.postings, 'posting')}{by}",
        evidence=_cite(count.ids, refs, evidence),
    )


def hiring_plan(brief: Brief) -> HiringPlan:
    """The draft plan for one finished brief."""
    request, market, rec = brief.request, brief.market, brief.recommendations
    refs = {e.id: e.ref for e in brief.evidence}
    evidence = [e.ref for e in brief.evidence if e.in_evidence]

    lead = set(rec.lead_skills)  # the brief's lead skills: named by two or more employers
    must = [c for c in market.skills if c.name in lead][:MAX_MUST_HAVES]
    # Every other skill, those named by the most employers first (ties keep the brief's order):
    # lead skills past the cap, then skills beyond the brief's list, then one employer's.
    rest = sorted((c for c in market.skills if c not in must), key=lambda c: -employers_naming(c))
    nice = rest[:MAX_NICE_TO_HAVES]

    stated = {lvl: n for lvl, n in market.seniority_mix.items() if lvl != "unknown" and n}
    if stated:
        mix = ", ".join(f"{n} {lvl}" for lvl, n in sorted(stated.items(), key=lambda kv: -kv[1]))
        text = f"Where postings state a level ({sum(stated.values())} of {market.same_job}): {mix}."
    else:
        text = f"None of the {market.same_job} postings for this job states a level."
    if request.seniority != "any":
        text += f" Requested: {request.seniority}."
    level_ids = [i for lvl, ids in market.level_ids.items() if lvl != "unknown" for i in ids]
    level = PlanItem(text=text, evidence=_cite(level_ids, refs, evidence))

    modes = {m: n for m, n in market.work_mode_mix.items() if m != "unknown" and n}
    work_mode = request.work_mode if request.work_mode != "any" else "any (not specified)"
    if modes:
        said = ", ".join(f"{n} {m}" for m, n in sorted(modes.items(), key=lambda kv: -kv[1]))
        work_mode += f"; postings that say: {said} (of {market.evidence})"

    o = brief.hiring_outlook
    label = o.label
    meaning, action = OUTLOOK[label]
    band = rec.salary_band
    if band is not None and label != "Favourable":
        converted = rec.salary_band_converted
        median = money(band.median, band.currency)
        if converted is not None:
            median += f", about {about(converted.median, converted.currency)}"
        salaries = f"{number(band.disclosed)} employer-disclosed salar{'y' if band.disclosed == 1 else 'ies'}"
        action += f" The median disclosed salary is {median} (from {salaries}, {band.confidence} confidence)."
    # The rule's own account (D96) when the brief has it: base outlook, then each move.
    why = o.reason
    if o.base is not None:
        why = f"base outlook {o.base}; " + ("; ".join(o.adjustments) if o.adjustments else "no adjustment")
    outlook = PlanItem(
        text=f"{label} (the brief's configured heuristic, {o.confidence} confidence; the assessment defines "
        f"it as {meaning}, but postings show demand only, not supply). {action}",
        evidence=why,
    )

    caveats = [brief.banner] if brief.banner else []
    if market.evidence == 0:
        caveats.append("No postings for this job were found, so this plan has no market evidence behind it.")
    caveats.append(
        "A draft from the brief's own figures: check it, and edit the must-haves, before you use it."
    )
    titles = ", ".join(f"{c.name} ({c.postings})" for c in market.titles[:3])
    share = percent(market.evidence / market.read) if market.read else "0%"
    return HiringPlan(
        title=rec.job_title,
        titles_used=titles or "none found",
        place=f"{place_and_country(request)} ({request.location_scope})",
        work_mode=work_mode,
        pay=rec.salary_text,
        must_haves=[_skill(c, refs, evidence) for c in must],
        nice_to_haves=[_skill(c, refs, evidence) for c in nice],
        skills_note=rec.skills_text,
        level=level,
        outlook=outlook,
        caveats=caveats,
        based_on=f"{_plural(market.evidence, 'relevant posting')} ({share} of the {number(market.read)} "
        f"read), brief of {brief.generated_at:%Y-%m-%d}",
    )


def plan_markdown(plan: HiringPlan, thread: str | None = None) -> str:
    """The plan as Markdown. Text from postings and the LLM (titles, skills) is escaped."""
    run = f" (run {thread})" if thread else ""

    def item(i: PlanItem) -> str:
        return f"- {md(i.text)}" + (f" _(evidence: {md(i.evidence)})_" if i.evidence else "")

    out = [
        f"# Draft hiring plan: {md(plan.title)}, {md(plan.place)}",
        "",
        f"_From the market brief{run}: {md(plan.based_on)}. "
        "E-numbers are the brief's relevant (evidence) postings._",
        "",
    ]
    for caveat in plan.caveats:  # one quote each: consecutive quote lines would merge into one
        out += [f"> {md(caveat)}", ""]
    out += [
        "| | |",
        "|---|---|",
        f"| Job title | {md(plan.title)} (titles employers use: {md(plan.titles_used)}) |",
        f"| Place | {md(plan.place)} |",
        f"| Work mode | {md(plan.work_mode)} |",
        f"| Pay | {md(plan.pay)} |",
        "",
        "## Screening bar",
        "",
        "**Must-haves** (skills named by two or more employers):",
        "",
    ]
    out += [item(i) for i in plan.must_haves] or ["- None: no skill is named by two or more employers."]
    out += ["", "**Nice-to-haves** (other skills postings name, most employers first):", ""]
    out += [item(i) for i in plan.nice_to_haves] or ["- None."]
    out += [
        "",
        f"_The brief on these skills: {md(plan.skills_note)}_",
        "",
        "## Level",
        "",
        item(plan.level),
        "",
    ]
    out += ["## What the hiring outlook means for this plan", "", f"- {md(plan.outlook.text)}"]
    out += [f"  _Why: {md(plan.outlook.evidence)}_", ""]
    return "\n".join(out)
