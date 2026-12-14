"""The brief's words: check the LLM's draft, fill in Python's numbers, render Markdown.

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
from collections.abc import Mapping, Sequence
from urllib.parse import quote

from scout.analysis.framing import money, offline_source
from scout.analysis.fx import about
from scout.analysis.market import is_broad_area
from scout.broadening import is_widen_note
from scout.evidence import appendix
from scout.models import (
    AuditResult,
    Brief,
    BriefDraft,
    BriefFrame,
    EvidencePosting,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketStats,
    Posting,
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
# Postings show employers' demand, never candidates: words about candidates are claims the facts
# cannot support (the live eval's most common overreach, docs/evals/brief.md). The one exception is
# the outlook reason when the rule itself assumed experienced people are scarcer (D73).
_SUPPLY_WORDS = re.compile(
    r"\b(candidates?|applicants?|job ?seekers?|talent (?:pool|supply))\b", re.IGNORECASE
)
_FEW_SAY = re.compile(r"\bfew postings\b", re.IGNORECASE)  # the low-confidence hedge (prompt)
_DIRECTIONAL = re.compile(r"\bdirectional(?:ly)?\b", re.IGNORECASE)  # the other hedge
# Counts of postings the brief read. {listed} (ads with the title, before any was read) is a separate
# count: in one sentence with one of these it reads as their total ("65 ads, of which 45 are
# relevant"), and they are not part of it: other searches add postings (D96).
_READ_COUNTS = {"evidence", "read", "employers", "same_job", "salary_covered", "skill_covered", "disclosed"}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# The outlook labels' own words. The brief has one label; a summary or insight that calls the market
# by another label's word ("hiring appears competitive" under Hard to fill) gives it two (D96).
_LABEL_WORDS = {
    "Favourable": re.compile(r"\bfavou?rable\b", re.IGNORECASE),
    "Competitive": re.compile(r"\bcompetitive\b", re.IGNORECASE),
    "Hard to fill": re.compile(r"\bhard(?:er)? to fill\b", re.IGNORECASE),
}
# A claim that the search looked beyond the requested place. Only a widened run may make it: the
# live check caught "the search widened beyond the place" when only the date window grew (D91).
_WIDER_PLACE = re.compile(
    r"\b(?:widen\w*|wider|broaden\w*|expand\w*|beyond)\b[^.]{0,40}?"
    r"(?:\b(?:place|area|location|region|city|cities|state|country|surrounding|nearby)\b|\{place\})"
    r"|\b(?:in and around|surrounding areas?|nearby (?:areas?|cities|towns)|neighbou?ring)\b",
    re.IGNORECASE,
)
_ADZUNA = re.compile(r"\badzuna\b", re.IGNORECASE)
# Facts about what postings state; "in the few postings that say" makes no sense on a count (D91).
_STATED = {"pay", "skills", "seniority", "work_mode"}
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


def _text_problems(where: str, text: str, allowed: set[str], *, supply_ok: bool = False) -> list[str]:
    problems = []
    if not supply_ok and (said := sorted({w.lower() for w in _SUPPLY_WORDS.findall(text)})):
        problems.append(
            f"{where}: talks about candidates ({', '.join(said)}); postings show employers' demand only"
        )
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
    if "evidence" in all_values(frame):  # postings were found: the summary is sized by the relevant ones
        if "{evidence}" not in draft.summary:
            problems.append(
                "summary: give the number of relevant postings, {evidence}: every figure is about them"
            )
        if "{listed}" in draft.summary:
            problems.append(
                "summary: {listed} counts ads before duplicates were removed or any was read; size the "
                "market by {evidence}, the relevant postings"
            )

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
        if insight.fact not in _STATED and _FEW_SAY.search(insight.text):
            problems.append(
                f"{where}: 'in the few postings that say' fits only what postings state (pay, skills, level, "
                "work mode); for a count write 'directional'"
            )
        elif fact.postings == 0 and _FEW_SAY.search(insight.text):
            problems.append(
                f"{where}: 'in the few postings that say' but no posting says; write that none do"
            )
        if fact.confidence == "high" and (_DIRECTIONAL.search(insight.text) or _FEW_SAY.search(insight.text)):
            problems.append(f"{where}: a hedge on a high-confidence finding; state it plainly")
        if sentences(insight.text) > 2 or len(insight.text) > MAX_INSIGHT_CHARS:
            problems.append(f"{where}: keep it to one or two short sentences")

    if frame.sampled and "demand" in facts and "demand" not in used:
        problems.append("insights: the market was sampled, so include the 'demand' fact (Adzuna's total)")
    if "local" in facts and "local" not in used:
        problems.append("insights: the search widened the place, so include the 'local' fact")

    texts = [("summary", draft.summary), ("outlook_reason", draft.outlook_reason)]
    texts += [(f"insight {i} ({d.fact})", d.text) for i, d in enumerate(draft.insights, 1)]
    for where, text in texts:
        others = [] if where == "outlook_reason" else [n for n in _LABEL_WORDS if n != frame.outlook.label]
        for other in others:  # the reason may explain the base label the adjustments moved from
            if said := _LABEL_WORDS[other].search(text):
                problems.append(
                    f"{where}: '{said.group()}' is the word of another outlook label; the brief's outlook "
                    f"is {frame.outlook.label}: write {{outlook}} or leave the label out"
                )
        for sentence in [] if where == "outlook_reason" else _SENTENCE.split(text):
            names = set(PLACEHOLDER.findall(sentence))
            if "listed" in names and (mixed := sorted(names & _READ_COUNTS)):
                problems.append(
                    f"{where}: {{listed}} and {{{mixed[0]}}} in one sentence read as if one were part of the "
                    "other; {listed} is a separate count: give it a sentence of its own"
                )
        if "local" not in facts and _WIDER_PLACE.search(text):
            problems.append(
                f"{where}: says the search looked beyond the place, but it searched {frame.general['place']} "
                "only (at most the date window grew); do not say it widened the place"
            )
        if frame.offline and _ADZUNA.search(text):
            problems.append(
                f"{where}: names Adzuna, but this run replayed ads saved earlier (offline); call them "
                "'the saved ads'"
            )

    if matching_option(draft.job_title, frame.title_options) is None:
        problems.append(f"job_title: {draft.job_title!r} is not one of the options {frame.title_options}")

    problems += _text_problems(
        "outlook_reason",
        draft.outlook_reason,
        general | set(frame.outlook.values),
        supply_ok="level" in frame.outlook.values,  # the rule's own seniority assumption
    )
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
    text = (
        f"{money(band.low, band.currency)} to {money(band.high, band.currency)} a year "
        f"({basis} of {band.disclosed} employer-disclosed salaries; median "
        f"{money(band.median, band.currency)}). Confidence: {pay.confidence} ({pay.basis})."
    )
    c = frame.converted_pay
    if c is not None:  # the user's currency, after the employers' own figures (D92)
        text += (
            f" In {c.currency}: about {about(c.low, c.currency)} to {about(c.high, c.currency)} "
            f"(median about {about(c.median, c.currency)}), at the ECB reference rates of {c.rates_date} "
            f"({c.rate})."
        )
    return text


def compose(
    *,
    request: HiringRequest,
    frame: BriefFrame,
    draft: BriefDraft,
    written_by: str,
    market: MarketStats,
    notes: RunNotes,
    generated_at,
    postings: Mapping[str, Posting],
    audit: AuditResult,
) -> Brief:
    """The final brief. The LLM's words, with Python's numbers, confidence, counts and ids, and
    the postings every insight rests on (the appendix)."""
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
            salary_band_converted=frame.converted_pay,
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
            base=outlook.base,
            base_reason=outlook.base_reason,
            activity=outlook.activity,
            adjustments=outlook.adjustments,
            basis=outlook.basis,
        ),
        run_notes=notes,
        written_by=written_by,
        market=market,
        evidence=appendix(insights, market, postings, request.market.currency),
        audit=audit,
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
            recent = (
                ""
                if q.recent_matches is None
                else f" ({q.recent_matches:,} in the last 7 days, Adzuna's count)"
            )
            parts.append(
                f"{q.title}: {q.fetched:,} of "
                f"{f'{q.total_matches:,}' if q.total_matches is not None else '?'}{recent}"
            )
    return (
        f"Search {i}{' (broadened)' if i > 1 else ''}: {attempt.where} ({attempt.scope}), "
        f"last {attempt.max_days_old} days, "
        f"{attempt.source}. {'; '.join(parts)}. {attempt.new_postings} new postings; "
        f"{attempt.relevant_after} matching the titles so far."
    )


def place_and_country(request: HiringRequest) -> str:
    """'Bangalore, India', or just 'India' when the place is the whole country."""
    place, country = request.location, request.market.name
    return place if place.casefold().strip() == country.casefold() else f"{place}, {country}"


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


OUTLOOK_DISCLAIMER = (
    "This is a directional MVP heuristic based on configured thresholds, not a validated labor-market "
    "prediction model."
)


def outlook_lines(o: HiringOutlook) -> list[str]:
    """The label and how the configured rule reached it: base outlook, recent-activity signal, the
    adjustment, the final label, the confidence, and that it is a heuristic. Python's words only."""
    if o.base is None:  # a brief saved before D96: its steps as they were
        lines = [
            f"**{o.confidence.capitalize()} confidence.** {md(o.reason)}",
            "",
            "_How the rule set the label:_",
            "",
        ]
        return lines + [f"- {md(step)}" for step in o.rule_steps]
    moves = (
        "; ".join(md(a) for a in o.adjustments) + "."
        if o.adjustments
        else "none, so the base outlook stands."
    )
    return [
        f"- **Base outlook:** {o.base}. {md(o.base_reason[:1].upper() + o.base_reason[1:])}.",
        f"- **Recent-activity signal:** {md(o.activity)}.",
        f"- **Adjustment{'s' if len(o.adjustments) > 1 else ''}:** {moves}",
        f"- **Final outlook:** {o.label}.",
        f"- **Confidence:** {o.confidence}, based on {md(o.basis)}.",
        "",
        f"_{OUTLOOK_DISCLAIMER}_",
    ]


# The insight topics (framing.build_facts) in the groups a reader looks for. Unknown topics, e.g.
# from a brief saved by another version, go last under "Other findings".
INSIGHT_GROUPS = {
    "Demand & volume": (
        "Demand and volume", "The requested place alone", "Top hiring employers", "How recent",
        "Job titles in use",
    ),
    "Compensation": ("Pay",),
    "Skills": ("Skills",),
    "Seniority": ("Seniority",),
    "Work mode": ("Work mode",),
}  # fmt: skip
OTHER_FINDINGS = "Other findings"


def insight_group(topic: str) -> str:
    return next((group for group, topics in INSIGHT_GROUPS.items() if topic in topics), OTHER_FINDINGS)


def data_source(brief: Brief) -> str:
    """Live or offline, said as plainly as the banner: offline counts are of saved ads."""
    if offline_source(brief.run_notes.searches):
        return (
            "Offline replay: ads saved during earlier live searches, not Adzuna today, so every figure "
            "describes the saved ads, not today's market."
        )
    if brief.run_notes.searches:
        return f"Live: the Adzuna API, searched on {brief.generated_at:%Y-%m-%d}."
    return "No search ran."


def postings_lines(brief: Brief) -> list[str]:
    """Each posting population under one name used everywhere, with what it is: fetched, unique,
    read, relevant (the evidence), employers, salary-covered, skill-covered, and the separate count
    of ads listed for the title. Each is the figure as computed, except two differences of the search
    funnel's own counts, so the line adds up: duplicates (fetched results repeating an id) and unique
    (distinct ids less reposts, which equals the market's distinct postings)."""
    f, notes, m = brief.run_notes.funnel, brief.run_notes, brief.market
    removed = []
    if f.fetched > f.unique:
        removed.append(
            f"{plural(f.fetched - f.unique, 'duplicate')} (the same ad found by more than one search)"
        )
    if f.reposts:
        removed.append(plural(f.reposts, "repost"))
    unique = f"after removing {' and '.join(removed)}" if removed else "no duplicates or reposts"
    other_levels = f" ({m.same_job:,} are this job at any level)" if m.same_job != m.evidence else ""
    band = brief.recommendations.salary_band
    in_band = (
        f"; {band.disclosed} used in the pay band" if band and band.disclosed != m.salary_disclosed else ""
    )
    lines = [
        f"Fetched: {f.fetched:,} — postings returned by the searches, before removing duplicates.",
        f"Unique: {f.unique - f.reposts:,} — {unique}.",
        f"Read: {notes.postings_analysed:,} — unique postings the LLM read "
        f"({notes.postings_not_read:,} could not be read).",
        f"Relevant (the evidence): {m.evidence:,} — postings read that are this job at the requested level"
        f"{other_levels}; every figure in the brief is about them.",
        f"Employers: {m.employers:,} — distinct employers among the relevant postings.",
        f"Salary-covered: {m.salary_disclosed:,} — relevant postings with an employer-disclosed salary"
        f"{in_band}.",
        f"Skill-covered: {m.skills_named_in:,} — relevant postings that name a skill in the part of each ad "
        "Adzuna shows (up to 500 characters).",
    ]
    first = brief.run_notes.searches[0] if brief.run_notes.searches else None
    if first and first.queries and first.queries[0].total_matches is not None:
        q = first.queries[0]
        ads = "saved ads" if offline_source(brief.run_notes.searches) else "ads Adzuna lists"
        lines.append(
            f"Listed (a separate count): {q.total_matches:,} — {ads} with {q.title} in the title for the "
            f"first search's {first.max_days_old} days, counted before duplicates were removed or any ad was "
            "read."
        )
    return lines


def to_markdown(brief: Brief) -> str:
    r = brief.request
    level = "" if r.seniority == "any" else f" · {r.seniority}"
    mode = "" if r.work_mode == "any" else f" · {r.work_mode}"
    offline = any(a.source.startswith("offline") for a in brief.run_notes.searches)
    out = [
        f"# Talent market brief: {md(r.role)} in {md(place_and_country(r))}",
        "",
        f"_{brief.generated_at:%Y-%m-%d}{md(level)}{md(mode)} · salaries in {r.market.currency}"
        + (
            (
                f" (band also in {md(r.currency)})"
                if brief.recommendations.salary_band_converted
                else f" ({md(r.currency)}: no band to convert)"
            )
            if r.currency != r.market.currency
            else ""
        )
        + " · "
        + ("offline replay of saved ads · " if offline else "")
        + f"{brief.run_notes.postings_analysed} postings read · words by {md(brief.written_by)}; "
        "every number computed in Python from the postings_",
        "",
        _credit(r),
        "",
    ]
    if brief.banner:
        out += [f"> **{md(brief.banner)}**", ""]
    out += ["## Summary", "", md(brief.summary), ""]

    out += [f"## Hiring outlook: {brief.hiring_outlook.label}", "", *outlook_lines(brief.hiring_outlook), ""]

    out += ["## Insights", ""]
    if not brief.insights:
        out += ["No findings: there were no postings for this job.", ""]
    refs = {e.id: e.ref for e in brief.evidence}
    evidence = [e.ref for e in brief.evidence if e.in_evidence]
    numbered = list(enumerate(brief.insights, 1))  # numbers kept: the appendix refers to them
    for group in [*INSIGHT_GROUPS, OTHER_FINDINGS]:
        found = [(i, insight) for i, insight in numbered if insight_group(insight.topic) == group]
        if not found:
            continue
        out += [f"### {group}", ""]
        for i, insight in found:
            if insight.topic == "Pay" and insight.confidence == "low":
                out += [
                    f"> **Thin salary evidence** ({md(insight.basis)}): read the pay figures as "
                    "directional, not as the market rate.",
                    "",
                ]
            cited = citation(i, insight.evidence_ids, refs, evidence)
            out += [
                f"- **{i}.** {md(insight.text)}  ",
                f"  _{md(insight.topic)} · **{insight.confidence}** confidence · {md(insight.basis)}"
                + (f" · evidence: {cited}" if cited else "")
                + "_",
            ]
        out.append("")

    rec = brief.recommendations
    concrete = [md(s) for s in rec.lead_skills if not is_broad_area(s)]
    broad = [md(s) for s in rec.lead_skills if is_broad_area(s)]
    skills = ", ".join(concrete) or ("no concrete skill" if broad else "no evidence-based list")
    if broad:  # named by the postings too, but a field rather than something to test for
        skills += f"; broader areas: {', '.join(broad)}"
    out += [
        "## Recommendations",
        "",
        "_Suggestions drawn from the figures above, for you to judge: not market facts._",
        "",
        f"- **Suggested job title:** {md(rec.job_title)}",
        f"- **Suggested salary band:** {md(rec.salary_text)}",
        f"- **Top skills to prioritise:** {skills} ({md(rec.skills_text)})",
        "",
    ]

    notes = brief.run_notes
    widened = [a for a in notes.assumptions if is_widen_note(a)]
    out += ["## Run notes", "", f"**Data:** {md(data_source(brief))}", "", "**Questions asked**", ""]
    if notes.questions:
        for qa in notes.questions:
            used = " (the default)" if qa.used_default else ""
            out.append(f"- {md(qa.question)} → {md(qa.answer)}{used}")
    else:
        out.append("- None: the request was clear enough to search.")
    out += ["", "**Searches**", ""]
    out += [f"- {md(_search_line(i, a))}" for i, a in enumerate(notes.searches, 1)] or ["- No search ran."]
    out += ["", "**Search expansions**", ""]
    out += [f"- {md(a)}" for a in widened] or ["- None: the search was not broadened."]
    out += ["", "**Postings**", ""]
    out += [f"- {md(line)}" for line in postings_lines(brief)]
    out += ["", "**Assumptions**", ""]
    out += [f"- {md(a)}" for a in notes.assumptions if a not in widened] or ["- None."]
    out += ["", "**Limitations and notes**", ""]
    out += [f"- {md(n)}" for n in notes.notes] or ["- None."]
    out += ["", *_audit_lines(brief), "", *_appendix_lines(brief)]
    return "\n".join(out) + "\n"


CITE_UP_TO = 8  # more postings than this: point to the appendix instead of listing them


def citation(number_: int, ids: Sequence[str], refs: Mapping[str, str], evidence: Sequence[str]) -> str:
    """'E3, E7' for a few postings; 'all 48 evidence postings (E1-E48)'; else a pointer."""
    cited = sorted((refs[i] for i in ids if i in refs), key=lambda r: int(r[1:]))
    if not cited:
        return ""
    if evidence and cited == list(evidence):
        return f"all {len(cited)} evidence postings ({evidence[0]}-{evidence[-1]})"
    if len(cited) <= CITE_UP_TO:
        return ", ".join(cited)
    return f"{len(cited)} postings, marked {number_} in the appendix"


def _credit(request: HiringRequest) -> str:
    """Adzuna's terms: credit the Adzuna API as the source, with "Jobs" linked to Adzuna."""
    return f"[Jobs]({request.market.adzuna_url}) by Adzuna: every posting comes from the Adzuna API."


def _audit_lines(brief: Brief) -> list[str]:
    result = brief.audit
    if result is None:
        return []
    if not result.problems:
        return [f"**Audit:** {result.checked} figures recomputed from the postings behind them: all match."]
    lines = [f"**Audit: {len(result.problems)} of {result.checked} figures do not match their postings**", ""]
    return lines + [f"- {md(problem)}" for problem in result.problems]


def _link(entry: EvidencePosting) -> str:
    if not entry.url:
        return ""
    return f"[ad]({quote(entry.url, safe=':/?=&%#~+-._')})"


def _appendix_lines(brief: Brief) -> list[str]:
    if not brief.evidence:
        return []
    lines = [
        "## Appendix: the postings behind this brief",
        "",
        _credit(brief.request) + " Only the title, employer, place, date, disclosed pay and a link are "
        "shown here. Insights: the numbered insights that rest on each posting.",
        "",
        "| Ref | Posted | Title | Employer | Place | Disclosed pay | Insights | Link |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in brief.evidence:
        posted = f"{e.posted:%Y-%m-%d}" if e.posted else "?"
        title = md(e.title) + ("" if e.in_evidence else " _(another level)_")
        cells = [e.ref, posted, title, md(e.employer or "?"), md(e.place or "?"), md(e.pay or "")]
        cells += [", ".join(map(str, e.insights)), _link(e)]
        lines.append("| " + " | ".join(cells) + " |")
    return lines
