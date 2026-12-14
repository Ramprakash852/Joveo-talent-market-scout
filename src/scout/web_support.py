"""The web UI's plain logic, kept out of the Streamlit page so it can be unit-tested.

Everything here turns form values into exactly what the graph expects on resume, the same values the
CLI sends: an option number, free text, or "" (= the offered default) per question; an empty dict to
approve the search plan, or only the fields the user changed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scout.analysis.framing import money, number
from scout.analysis.fx import about
from scout.broadening import is_widen_note
from scout.config import Settings, load_settings
from scout.graph import build_graph, open_checkpointer
from scout.llm import build_llms, enable_llm_cache
from scout.log import configure_logging
from scout.memory import open_store
from scout.models import Brief, HiringRequest, QAPair, SearchPlan
from scout.progress import plan_line
from scout.report import data_source, md, place_and_country, postings_lines
from scout.sources import make_job_source
from scout.sources.offline import saved_searches
from scout.state import ScoutContext

OTHER = "Other (type below)"
WINDOWS = (30, 60, 90)
RECURSION_LIMIT = 50  # as the CLI: a routing bug fails fast


# --- Dependencies (replaced by fakes in tests) ------------------------------------------------
def load_base_settings() -> Settings:
    settings = load_settings()
    configure_logging(settings.log_level, settings.secret_values())
    settings.export_tracing_env()
    if settings.llm_cache:
        enable_llm_cache(settings)
    return settings


def make_context(settings: Settings, source: str) -> ScoutContext:
    """The run context for one data source ("offline" or "adzuna"); never checkpointed."""
    chosen = settings.model_copy(update={"jobs_source": source})
    return ScoutContext(settings=chosen, llms=build_llms(chosen), job_source=make_job_source(chosen))


def open_graph(settings: Settings) -> Any:
    """The same graph as the CLI, with both memories: checkpointer (the run), Store (the user)."""
    return build_graph(open_checkpointer(settings.checkpoint_db), open_preferences(settings))


def open_preferences(settings: Settings) -> Any:
    return open_store(settings.preferences_db)


def run_config(settings: Settings, thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": settings.max_concurrency,
        "recursion_limit": RECURSION_LIMIT,
    }


# --- Form values -> resume values -------------------------------------------------------------
def clarification_answers(
    questions: Sequence[Mapping[str, Any]], picks: Mapping[str, str], others: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    """{"answers": {question id: "2" | free text | ""}}: what `scout run` sends for the same answers.
    A picked option becomes its number; "Other" sends the typed text ("" if none = the default)."""
    answers: dict[str, str] = {}
    for question in questions:
        qid, options = question["id"], list(question.get("options") or [])
        pick = picks.get(qid)
        if pick in options:
            answers[qid] = str(options.index(pick) + 1)
        else:
            answers[qid] = (others.get(qid) or "").strip()
    return {"answers": answers}


def plan_edits(
    plan: SearchPlan, titles: Sequence[str] | str, where: str, scope: str, days: int
) -> dict[str, Any]:
    """Only what the user changed ({} approves the plan as it is), as the review pause expects.
    `titles`: the chips the user kept or typed, or a comma-separated string."""
    edits: dict[str, Any] = {}
    chips = titles.split(",") if isinstance(titles, str) else titles
    new_titles = list(dict.fromkeys(t.strip() for t in chips if t.strip()))
    if new_titles and new_titles != plan.titles():
        edits["titles"] = new_titles
    if where.strip() and where.strip() != plan.where:
        edits["where"] = where.strip()
    if scope != plan.scope:
        edits["scope"] = scope
    if days != plan.max_days_old and days in WINDOWS:
        edits["max_days_old"] = days
    return edits


def default_option(question: Mapping[str, Any]) -> int:
    """The index the radio starts on: the offered default."""
    options = list(question.get("options") or [])
    return options.index(question["default"]) if question.get("default") in options else 0


# --- The finished brief, for the page -----------------------------------------------------------
def brief_sections(markdown: str, banner: str | None = None) -> tuple[str, str]:
    """(the brief itself, its run notes), split at the run notes; the appendix becomes a table.
    The banner is left out of the brief when the page already shows it above the figures."""
    body, _, rest = markdown.partition("## Run notes")
    if banner:
        body = body.replace(f"> **{md(banner)}**\n\n", "", 1)
    notes = rest.split("## Appendix", 1)[0]
    return body, ("## Run notes" + notes) if rest else ""


def evidence_rows(brief: Brief) -> list[dict[str, Any]]:
    return [
        {
            "Ref": e.ref,
            "Posted": f"{e.posted:%Y-%m-%d}" if e.posted else "",
            "Title": e.title + ("" if e.in_evidence else " (another level)"),
            "Employer": e.employer or "",
            "Place": e.place or "",
            "Disclosed pay": e.pay or "",
            "Insights": ", ".join(map(str, e.insights)),
            "Link": e.url or "",
        }
        for e in brief.evidence
    ]


# --- Cards (D94) ---------------------------------------------------------------------------------
def role_card(values: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(label, value, where it came from) for the role card: what the agent understood. A value
    the user did not give is tagged "remembered" (the Store, D93) or "not specified"."""
    request = values.get("request")
    if not isinstance(request, HiringRequest):
        return [("Request", str(values.get("raw_request", "")), "being read")]
    said = list(values.get("assumptions") or [])

    def tag(prefix: str) -> str:
        note = next((a for a in said if a.startswith(prefix)), "")
        if "remembered" in note:
            return "remembered"
        return "not specified" if "not specified" in note or "local currency" in note else ""

    return [
        ("Role", request.role, ""),
        ("Place", f"{place_and_country(request)} ({request.location_scope})", tag("Country:")),
        ("Level", request.seniority, tag("Seniority:")),
        ("Work mode", request.work_mode, tag("Work mode:")),
        ("Currency", request.currency, tag("Currency:")),
    ]


def run_status(snapshot: Any) -> str:
    if snapshot.interrupts:
        kind = snapshot.interrupts[0].value.get("kind")
        return (
            "Waiting for your answers" if kind == "clarification" else "Waiting for you to check the search"
        )
    if snapshot.next:
        return "Stopped: its progress is saved"
    values = snapshot.values or {}
    if values.get("abort_reason"):
        return "Stopped"
    return "Brief ready" if isinstance(values.get("brief"), Brief) else "Working"


def answered_lines(values: Mapping[str, Any]) -> list[str]:
    """The questions already answered, as a card shows them: "Which engineer? → Software Engineer"."""
    lines = []
    for qa in values.get("qa_log") or []:
        qa = QAPair.model_validate(qa)
        lines.append(f"{qa.question} → {qa.answer}" + (" (the default)" if qa.used_default else ""))
    return lines


def decision_lines(values: Mapping[str, Any]) -> list[str]:
    """What was decided before and during the search: was the request clear (or what was asked
    and answered), the search and who approved it, and whether it was broadened. From the run's
    own records only; the conclusions ("clear", "not broadened") once the search has run."""
    said = list(values.get("assumptions") or [])
    asked = [f"Asked: {line}" for line in answered_lines(values)]
    unasked = [a for a in said if a.startswith("Proceeded without clarifying")]
    widened = [f"Search broadened: {a}" for a in said if is_widen_note(a)]
    searched = approved_search(values)
    clear = not asked and not unasked  # "proceeded without clarifying" is not a clear request
    lines = [*asked, *unasked]
    if searched:
        if clear and not widened:
            lines.insert(0, "No clarification or search expansion was required.")
        elif clear:
            lines.insert(0, "The request was clear: no clarifying questions were needed.")
        lines.append(f"Search: {searched}")
        lines += widened or ([] if clear else ["The search was not broadened."])
    if values.get("abort_reason"):
        lines.append(f"Stopped: {values['abort_reason']}")
    return lines


def process_lines(brief: Brief) -> list[str]:
    """What the agent did, from the finished brief: live or offline, the searches, the postings."""
    searches = brief.run_notes.searches
    broadened = len(searches) - 1
    ran = (
        f"{len(searches)} searches ({broadened} broadened)."
        if broadened
        else "1 search, not broadened."
        if searches
        else "No search ran."
    )
    return [f"Data: {data_source(brief)}", f"Searches: {ran}", *postings_lines(brief)]


def approved_search(values: Mapping[str, Any]) -> str | None:
    """The search that ran, and who approved it; None before the search was approved."""
    plan = values.get("search_plan")
    if not isinstance(plan, SearchPlan) or not values.get("search_attempts"):
        return None
    said = list(values.get("assumptions") or [])
    edited = next((a for a in said if a.startswith("Search plan edited by the user")), None)
    if edited:
        who = "edited and approved by you"
    elif "Search plan reviewed and approved by the user" in said:
        who = "approved by you"
    else:
        who = "approved automatically (plan review skipped)"
    return f"{plan_line(plan)} — {who}"


def cost_line(source: str | None, settings: Settings, calls_made: int) -> str:
    """The most the search can cost, shown before it runs."""
    if source == "adzuna":
        return (
            f"At most {settings.adzuna_max_calls_per_run} Adzuna API calls for this run, broadening "
            f"included (its budget). This machine has made {calls_made} so far."
        )
    return "Free: an offline replay of saved ads, no API calls."


def headline(brief: Brief) -> list[tuple[str, str, str]]:
    """(label, value, help) for the quick figures above the brief; all are the brief's own. The
    outlook is not repeated here: the brief's own section shows it with its reason."""
    market = brief.market
    band, converted = brief.recommendations.salary_band, brief.recommendations.salary_band_converted
    if band is not None:
        pay = money(band.median, band.currency)
        pay_help = (
            f"median of {band.disclosed} employer-disclosed salaries, from "
            f"{number(market.salary_disclosed)} salary-covered postings"
        )
        if converted is not None:
            in_theirs = about(converted.median, converted.currency)
            pay_help += f"; about {in_theirs} at the ECB rates of {converted.rates_date}"
    else:
        pay = "not disclosed"
        pay_help = f"too few for a band: {number(market.salary_disclosed)} salary-covered postings"
    floor = "at least " if market.listed_matches else ""  # a sampled market: counts are of the sample
    return [
        (
            "Relevant postings",
            number(market.evidence),
            f"this job at the requested level, of the {number(market.read)} postings read (the evidence)",
        ),
        ("Employers", f"{floor}{number(market.employers)}", "distinct employers among the relevant postings"),
        ("Median pay", pay, pay_help),
    ]


def saved_search_lines(directory: Path) -> list[str]:
    """What an offline run can replay, one line per saved search: "Data Analyst · Bangalore (IN)"."""
    return [f"{title} · {where} ({country.upper()})" for title, where, country in saved_searches(directory)]


def no_math(markdown: str) -> str:
    """Streamlit renders $...$ as LaTeX: a dollar sign in a job title must stay a dollar sign."""
    return markdown.replace("$", "\\$")
