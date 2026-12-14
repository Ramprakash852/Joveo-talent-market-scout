"""Pydantic models: the data that flows through the agent.

Kept in ONE importable module on purpose. LangGraph checkpoints record each
object's class path, so moving or renaming these classes would break
`scout resume` for runs saved earlier.

Every model stored in graph state must be listed in STATE_MODELS, the
checkpoint serializer's allow-list. A model missing from that explicit list is
BLOCKED when a checkpoint is loaded and comes back as a plain dict (verified):
a fresh run works, but a resumed run breaks. A test checks the list is complete.

Sections follow the agent: run inputs and policy, intake, search planning, postings, reading the
postings, and the brief.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Seniority = Literal["any", "entry", "mid", "senior", "lead"]
WorkMode = Literal["any", "onsite", "hybrid", "remote"]
LocationScope = Literal["city", "region", "country"]
CountryCode = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
]  # fmt: skip


@dataclass(frozen=True)
class Market:
    """A country Adzuna covers, with its salary currency and the domain to credit."""

    name: str
    currency: str
    adzuna_url: str


# The 19 markets in Adzuna's official API spec. Anything else is "unsupported", not "few postings".
MARKETS: dict[str, Market] = {
    "gb": Market("United Kingdom", "GBP", "https://www.adzuna.co.uk/"),
    "us": Market("United States", "USD", "https://www.adzuna.com/"),
    "at": Market("Austria", "EUR", "https://www.adzuna.at/"),
    "au": Market("Australia", "AUD", "https://www.adzuna.com.au/"),
    "be": Market("Belgium", "EUR", "https://www.adzuna.be/"),
    "br": Market("Brazil", "BRL", "https://www.adzuna.com.br/"),
    "ca": Market("Canada", "CAD", "https://www.adzuna.ca/"),
    "ch": Market("Switzerland", "CHF", "https://www.adzuna.ch/"),
    "de": Market("Germany", "EUR", "https://www.adzuna.de/"),
    "es": Market("Spain", "EUR", "https://www.adzuna.es/"),
    "fr": Market("France", "EUR", "https://www.adzuna.fr/"),
    "in": Market("India", "INR", "https://www.adzuna.in/"),
    "it": Market("Italy", "EUR", "https://www.adzuna.it/"),
    "mx": Market("Mexico", "MXN", "https://www.adzuna.com.mx/"),
    "nl": Market("Netherlands", "EUR", "https://www.adzuna.nl/"),
    "nz": Market("New Zealand", "NZD", "https://www.adzuna.co.nz/"),
    "pl": Market("Poland", "PLN", "https://www.adzuna.pl/"),
    "sg": Market("Singapore", "SGD", "https://www.adzuna.sg/"),
    "za": Market("South Africa", "ZAR", "https://www.adzuna.co.za/"),
}


class _Model(BaseModel):
    """Base for our own models: unknown fields are a bug, so reject them."""

    model_config = ConfigDict(extra="forbid")


# --- Intake: what the LLM returns -----------------------------------------------------------
# Docstrings and descriptions of these three classes are sent to the model as part of the
# JSON schema, so they are written for the model. No defaults: every key must be present
# (null when unknown), which both Gemini and Groq's strict mode handle reliably.
class ParsedRequest(_Model):
    """What the request asks for; null for anything it does not state."""

    role: str | None = Field(
        description="Job title in title case WITHOUT seniority words (those go in seniority); null if none"
    )
    location: str | None = Field(description="Place as written, e.g. 'Bangalore' or 'Texas'; null if none")
    location_scope: LocationScope | None = Field(
        description="city (city or metro area), region (state/province), or country"
    )
    country_code: str | None = Field(
        description="Best-guess ISO 3166-1 alpha-2 code, lower case ('gb' for the UK), whenever a place is "
        "named, even if you also ask which place is meant; null only when no place is named"
    )
    country_name: str | None = Field(description="Country name in English, or null")
    seniority: Seniority | None = Field(description="Only if the request states it, else null")
    work_mode: WorkMode | None = Field(description="Only if the request states it, else null")
    currency: str | None = Field(description="ISO 4217 code, only if the request states one, else null")


class ProposedQuestion(_Model):
    """One multiple-choice question about the role or the location."""

    topic: Literal["role", "location"] = Field(
        description="role, or location (which place, or how wide an area to search)"
    )
    reason: str = Field(description="Why the answer changes which job postings would be searched")
    question: str = Field(description="Short question for the recruiter")
    options: list[str] = Field(description="2-5 concrete choices")
    default: str = Field(description="One of the options; see the rules for which one")


class RequestAssessment(_Model):
    """Your reading of the request, and any questions whose answers would change the search."""

    parsed: ParsedRequest
    questions: list[ProposedQuestion] = Field(
        description="0-2 questions, at most one per topic; empty when the request is clear"
    )
    assumptions: list[str] = Field(
        description="Interpretations you made, e.g. 'Bangalore means Bengaluru, India'"
    )


# --- Intake: what the graph stores ---
class HiringRequest(_Model):
    """The validated request every later node works from."""

    role: str
    location: str
    location_scope: LocationScope = "city"
    country_code: CountryCode
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str = Field(pattern=r"^[A-Z]{3}$")  # the currency the brief reports in

    @property
    def market(self) -> Market:
        return MARKETS[self.country_code]


class Question(_Model):
    """A question waiting for the user, with a stable id so answers can be matched."""

    id: str
    topic: Literal["role", "location"]
    text: str
    options: list[str] = Field(default_factory=list)  # empty = free-text answer
    default: str | None = None  # used when the user presses Enter
    reason: str = ""


class QAPair(_Model):
    """One question, what was offered, and the answer actually used. Printed in the run notes.

    The options and default are kept so the next intake prompt can show them: the final
    round tells the model to fall back to "the default that was offered".
    """

    round: int
    question: str
    answer: str
    used_default: bool = False
    options: list[str] = Field(default_factory=list)
    default: str | None = None


# The salary currencies of the 19 markets. Anything else would need FX conversion we don't have.
SUPPORTED_CURRENCIES = frozenset(m.currency for m in MARKETS.values())


class RequestOverrides(_Model):
    """Optional CLI flags. They always win over what the LLM parses from free text."""

    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    currency: str | None = Field(default=None, description="ISO 4217 code of one of the markets, e.g. INR")

    @field_validator("currency")
    @classmethod
    def _known_currency(cls, value: str | None) -> str | None:
        if value is not None and value not in SUPPORTED_CURRENCIES:
            raise ValueError(f"currency must be one of {', '.join(sorted(SUPPORTED_CURRENCIES))}")
        return value


class Preferences(_Model):
    """What the long-term memory (a LangGraph Store, scout.memory) remembers about the user across
    runs (D93). Only what the user stated; None = nothing remembered."""

    currency: str | None = None  # from --currency (or the web form)
    work_mode: WorkMode | None = None  # from --work-mode (or the web form); never "any"
    country: CountryCode | None = None  # the market of the user's last finished run

    @field_validator("currency")
    @classmethod
    def _known_currency(cls, value: str | None) -> str | None:
        return value if value in SUPPORTED_CURRENCIES else None

    @field_validator("work_mode")
    @classmethod
    def _not_any(cls, value: WorkMode | None) -> WorkMode | None:
        return None if value == "any" else value


class RunPolicy(_Model):
    """Thresholds for one run, copied from Settings into state when the run starts.

    Routing functions only see state, so the numbers they compare against
    live here. Saving them in the checkpoint also means a resumed run uses
    exactly the thresholds it started with, and the brief can print them.
    """

    max_clarification_rounds: int = Field(default=2, ge=0, le=3)
    max_queries: int = Field(default=3, ge=1, le=5)  # title variants per search (each costs API calls)
    max_days_old: int = Field(default=30, ge=1, le=90)  # first search window; broadening may widen it
    target_postings: int = Field(default=150, ge=10, le=500)  # how many postings a search tries to collect
    min_relevant_postings: int = Field(default=30, ge=1)
    max_broaden_attempts: int = Field(default=2, ge=0, le=2)  # the assessment allows at most two
    broaden_days_old: int = Field(default=60, ge=1, le=90)  # first broadening step: look further back
    broaden_max_calls: int = Field(default=2, ge=1, le=4)  # job-API calls one broadened search may spend
    first_search_max_calls: int = Field(default=3, ge=1, le=10)  # 3 + 2 + 2 = 7 of the 8-call run budget
    batch_size: int = Field(default=20, ge=1, le=50)
    min_disclosed_salaries: int = Field(default=3, ge=1)
    max_brief_attempts: int = Field(default=2, ge=1, le=3)


# --- Search planning ---------------------------------------------------------------------
# The plan IS the planner's search_jobs tool call (D18). The tool's arguments are exactly what
# the model decides (SearchCall: which titles, and where); everything else in the plan is
# Python's (SearchPlan adds scope, window and target), and the tool reads those from state.
class JobQuery(_Model):
    """One job title to search for. JobQuery's descriptions are part of the tool schema the model sees."""

    title: str = Field(description="A job title, without seniority words, places or work modes")
    match: Literal["title", "keywords"] = Field(
        description="title: all words must appear in the job title (precise); keywords: anywhere in the ad"
    )


class SearchCall(_Model):
    """The model's decision, mirroring search_jobs' arguments (a test keeps the two in step)."""

    queries: list[JobQuery]
    where: str


class SearchPlan(SearchCall):
    """The full plan: the model's call after Python's guardrails, plus what Python owns."""

    scope: LocationScope
    max_days_old: int
    target_postings: int
    max_calls: int | None = None  # job-API calls this search may spend (D60); None: only the run's budget
    # Window step only: the page each title starts at. Results are newest first, so a longer
    # window begins with the ads the shorter one already returned (D60).
    first_pages: dict[str, int] = Field(default_factory=dict)

    def titles(self) -> list[str]:
        return [q.title for q in self.queries]

    def call(self) -> dict:
        """The tool-call arguments: only the model-facing part of the plan."""
        return self.model_dump(include=set(SearchCall.model_fields))


class PlanReview(_Model):
    """What a UI sends back from the plan-review pause. All None means: approved as is."""

    titles: list[str] | None = None
    where: str | None = None
    scope: LocationScope | None = None
    max_days_old: Literal[30, 60, 90] | None = None

    @field_validator("where")
    @classmethod
    def _blank_where_is_no_change(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @field_validator("titles")
    @classmethod
    def _blank_titles_are_dropped(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return [t.strip() for t in value if t.strip()] or None


class Posting(_Model):
    """One job ad after normalization. Source-neutral: the Adzuna client maps its fields onto it."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    area: list[str] = Field(default_factory=list)  # e.g. ["India", "Karnataka", "Bangalore"]
    created: datetime | None = None
    description: str = ""  # Adzuna gives a ~500-character snippet, never the full ad
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    # True = an estimate (Adzuna's own), NOT disclosed by the employer. Unknown counts as an
    # estimate, so only salaries a source positively marks as disclosed reach the band (D12).
    salary_is_predicted: bool = True
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    source: str = "adzuna"
    matched_query: str | None = None
    repost_of: str | None = None  # the kept copy's id when this is the same ad posted again (D58)


class Funnel(_Model):
    """How many postings survived each step. Printed in the brief's run notes."""

    fetched: int = 0  # results returned by the job API, before any de-duplication
    unique: int = 0  # distinct posting ids
    reposts: int = 0  # the same ad posted again (D58): kept in state, never counted or analysed
    relevant_prescreen: int = 0  # distinct postings matching an approved title (D59): the "enough?" check
    relevant_llm: int | None = None  # set after the LLM reads each posting
    with_disclosed_salary: int | None = None


class QueryResult(_Model):
    """What one title query returned. Kept for the run notes: where every posting came from."""

    title: str
    match: Literal["title", "keywords"] = "title"
    total_matches: int | None = None  # what the job source reports for the whole window
    fetched: int = 0  # postings received for this query
    new: int = 0  # of those, not already found by an earlier query
    pages: list[int] = Field(default_factory=list)
    error: str | None = None
    skipped: str | None = None  # e.g. "target already reached"
    # Adzuna's own count of these ads posted in the last 7 days: fetched only when the market was
    # sampled (more matches than we read), so pace comes from the market, not our pages (D88).
    recent_matches: int | None = None


class SearchAttempt(_Model):
    """One executed search (the first, or a broadened one)."""

    attempt: int
    source: str  # "adzuna (live)" or "offline recordings (...)"
    where: str
    scope: LocationScope
    max_days_old: int
    queries: list[QueryResult]
    new_postings: int
    relevant_after: int = 0  # the "enough?" count after this attempt, e.g. 12 -> 21 -> 25


# --- Reading the postings ---------------------------------------------------------------------
# The LLM answers questions about the TEXT of each posting (PostingReading); Python computes
# every number from those answers (MarketStats). "The LLM reads and judges; Python counts."
ReadSeniority = Literal["entry", "mid", "senior", "lead", "unknown"]
ReadWorkMode = Literal["onsite", "hybrid", "remote", "unknown"]


class PostingReading(_Model):
    """What the LLM read in one posting's title and snippet."""

    id: str = Field(description="The posting id, copied exactly from the <posting> tag.")
    same_job: bool = Field(
        description="True if this is the requested role (the same daily work), at any seniority level."
    )
    seniority: ReadSeniority = Field(
        description="The level the title or text states; unknown if neither does."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Up to 8 skills, tools or methods literally named in the title or text, short names. "
        "Never guess.",
    )
    work_mode: ReadWorkMode = Field(default="unknown", description="Only if the text states it.")
    min_years: int | None = Field(
        default=None, ge=0, le=40, description="Minimum years of experience, if stated."
    )

    @field_validator("skills")
    @classmethod
    def _clean_skills(cls, skills: list[str]) -> list[str]:
        """Lenient: a 9th skill or a long phrase is trimmed, not a reason to reject the batch."""
        return [s.strip() for s in skills if s.strip() and len(s.strip()) <= 40][:8]


class BatchReading(_Model):
    """The LLM's answer for one batch: one reading per posting, in any order."""

    readings: list[PostingReading]


class Count(_Model):
    """How many evidence postings share something (a title, a skill, an employer), with their ids."""

    name: str
    postings: int
    share: float  # of the evidence set, 0-1
    ids: list[str]
    employers: int | None = None  # distinct employers among them (skills only, D84)


class TitleYield(_Model):
    """What one searched title brought in: did the variant find the same job, or noise?"""

    title: str
    found: int  # distinct postings first found by this title
    same_job: int


class SalaryBand(_Model):
    """A band from employer-disclosed salaries only (D12, D56); never Adzuna's estimates."""

    currency: str
    disclosed: int  # salaries used
    excluded: int  # left out: excluded_not_annual + excluded_high
    low: float
    median: float
    high: float
    basis: Literal["p25-p75", "min-max"]
    confidence: Literal["low", "medium", "high"]
    ids: list[str]
    excluded_not_annual: int = 0  # under the currency's annual floor, or under a quarter of the median
    excluded_high: int = 0  # over 4 times the median: probably a typo (D83)


class ConvertedPay(_Model):
    """The pay band in the user's currency at a fixed, dated reference rate (D92). The employers'
    own figures stay first; only the band is converted, never single salaries."""

    currency: str
    low: float
    median: float
    high: float
    rate: str  # e.g. "1 USD = 92.43 INR"
    rates_date: str  # the day of the reference rates, e.g. "2026-12-11"


class MarketStats(_Model):
    """Every number the brief may use, computed in Python with the posting ids behind it."""

    distinct: int = 0  # distinct postings collected (reposts excluded)
    read: int = 0  # read by the LLM
    not_read: int = 0  # their batch never got a valid answer
    same_job: int = 0
    evidence: int = 0  # the same job AND a fitting level: the set every figure below is about
    evidence_ids: list[str] = Field(default_factory=list)
    by_title: list[TitleYield] = Field(default_factory=list)
    titles: list[Count] = Field(default_factory=list)  # most common titles in the evidence set
    skills: list[Count] = Field(
        default_factory=list
    )  # top skills named in the postings (user: evidence only)
    skills_named_in: int = 0  # evidence postings naming at least one skill (coverage)
    skills_dropped: int = 0  # skills the LLM gave that are not in the posting's text
    salary: SalaryBand | None = None
    salary_disclosed: int = 0  # evidence postings with an employer-disclosed salary
    salary_disclosed_ids: list[str] = Field(default_factory=list)  # their ids (also when there is no band)
    salary_not_annual_ids: list[str] = Field(default_factory=list)  # left out: probably hourly or monthly
    salary_typo_ids: list[str] = Field(default_factory=list)  # left out: over 4 times the median
    salary_estimates_ignored: int = 0  # evidence postings with only an Adzuna estimate
    employers: int = 0
    top_employer: Count | None = None  # = top_employers[0]; kept so earlier checkpoints still load
    top_employers: list[Count] = Field(default_factory=list)  # the most active hiring employers
    newest_posting: datetime | None = None  # ages below count back from this, not from today
    median_age_days: float | None = None
    # Pace (D67, D73): over the 30 days before the newest posting, so a 60-day window does not
    # dilute it. Steady demand would put about 7/30 = 23% in the last 7 days.
    postings_last_30_days: int = 0  # evidence postings in those 30 days (undated ones count as recent)
    employers_last_30_days: int = 0  # distinct employers among them (the outlook's demand signal)
    share_last_7_days: float | None = None  # of the DATED postings in those 30 days, or Adzuna's counts
    # Set when the market was sampled: Adzuna's counts of the requested title's ads in the last 7
    # and 30 days. share_last_7_days is then their ratio, not the sample's (D88).
    recent_matches: int | None = None
    listed_matches: int | None = None
    seniority_mix: dict[str, int] = Field(default_factory=dict)  # of the same-job postings, any level
    level_ids: dict[str, list[str]] = Field(default_factory=dict)  # seniority_mix's posting ids
    work_mode_mix: dict[str, int] = Field(default_factory=dict)
    work_mode_ids: dict[str, list[str]] = Field(default_factory=dict)  # work_mode_mix's posting ids
    read_by: dict[str, int] = Field(
        default_factory=dict
    )  # batches read per model (fallbacks judge differently)


# --- The brief -------------------------------------------------------------------------------
# Python frames the brief (BriefFrame: facts with their numbers, confidence and posting ids;
# the outlook label; title options). The LLM writes the words around them (BriefDraft), with
# every number as a {placeholder} Python fills in. The final Brief is the JSON output.
Confidence = Literal["high", "medium", "low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
EvidenceStatus = Literal["sufficient", "thin", "none"]


class Fact(_Model):
    """One finding Python can stand behind: what the brief may say, and the postings behind it."""

    id: str  # e.g. "demand", "pay"
    topic: str  # e.g. "Demand and volume"
    statement: str  # Python's own wording, with {placeholders}: the template brief uses it
    values: dict[str, str]  # placeholder -> formatted value, e.g. {"evidence": "48"}
    postings: int  # how many postings the finding rests on
    confidence: Confidence
    basis: str  # why that confidence, e.g. "12 postings; covers 12 of 48 (partial)"
    ids: list[str]


class Outlook(_Model):
    """The hiring-outlook label, chosen by a fixed rule from demand signals (D20, D73)."""

    label: OutlookLabel
    confidence: Confidence
    postings: int  # the postings the signals come from
    values: dict[str, str]  # the signals as placeholders, e.g. {"employers_30d": "43"}
    steps: list[str]  # how the rule reached the label, in plain words
    reason: str  # Python's own one-sentence reason, with {placeholders} (the template uses it)
    # The rule's reasoning in parts (D96): the base level from the employer count, the recent-activity
    # signal, each move a signal made (with the levels before and after), and what the confidence
    # rests on. Defaults only so frames and briefs saved before still load.
    base: OutlookLabel | None = None
    base_reason: str = ""  # e.g. "40 employers posted this job in Bangalore in the 30 days ..."
    activity: str = ""  # e.g. "High: 40% of the relevant postings from the last 30 days ..."
    adjustments: list[str] = Field(default_factory=list)  # e.g. ["... one level harder (A → B)"]
    basis: str = ""  # e.g. "45 relevant postings from 40 employers; never above medium ..."


class BriefFrame(_Model):
    """Everything Python decides before the LLM writes: the LLM chooses and phrases, never counts."""

    evidence_status: EvidenceStatus
    banner: str | None  # Python's warning when evidence is thin or missing (D61)
    facts: list[Fact]
    outlook: Outlook
    general: dict[str, str]  # placeholders any text may use: role, place, country
    title_options: list[str]  # the LLM picks the recommended title from these
    lead_skills: list[Count]  # skills named in at least 2 evidence postings, most common first
    skills_note: str  # e.g. "directional: only 12 of 48 postings name a skill"
    summary: str  # Python's own summary, with {placeholders} (the template uses it)
    currency_note: str | None = None  # the user's currency is not the market's: what is converted (D92)
    sampled: bool = False  # Adzuna lists more ads than were read: counts are of the sample (D88)
    offline: bool = False  # replayed saved ads, not Adzuna today: counts are of the saved ads (D91)
    converted_pay: ConvertedPay | None = None  # the band in the user's currency, when it differs (D92)


# What the LLM returns. Descriptions are written for the model (they are part of the schema).
class InsightDraft(_Model):
    """One insight about exactly one fact."""

    fact: str = Field(description="The id of ONE fact from the list")
    text: str = Field(
        description="One or two sentences for the client. Numbers only as {placeholders} of that fact "
        "or the general ones; no digits"
    )


class BriefDraft(_Model):
    """The narrative of the brief. Every number is written as a {placeholder} from the facts."""

    summary: str = Field(description="2-3 sentences on the market for this role and place")
    insights: list[InsightDraft] = Field(description="3-6 insights, most useful first, each a different fact")
    job_title: str = Field(description="Exactly one of the title options")
    outlook_reason: str = Field(description="ONE sentence: why the given outlook label fits the signals")


# The final brief: the JSON output (and the source of the Markdown).
class Insight(_Model):
    topic: str
    text: str
    confidence: Confidence
    postings: int
    basis: str
    evidence_ids: list[str]


class Recommendations(_Model):
    job_title: str
    salary_band: SalaryBand | None  # employer-disclosed salaries only
    salary_band_converted: ConvertedPay | None = None  # the same band in the user's currency (D92)
    salary_text: str
    lead_skills: list[str]
    skills_text: str


class HiringOutlook(_Model):
    label: OutlookLabel
    reason: str
    confidence: Confidence
    signals: dict[str, str]
    rule_steps: list[str]
    # The rule's reasoning in parts (D96): the base level from the employer count, the recent-activity
    # signal, each move a signal made (with the levels before and after), and what the confidence
    # rests on. Defaults only so frames and briefs saved before still load.
    base: OutlookLabel | None = None
    base_reason: str = ""  # e.g. "40 employers posted this job in Bangalore in the 30 days ..."
    activity: str = ""  # e.g. "High: 40% of the relevant postings from the last 30 days ..."
    adjustments: list[str] = Field(default_factory=list)  # e.g. ["... one level harder (A → B)"]
    basis: str = ""  # e.g. "45 relevant postings from 40 employers; never above medium ..."


class RunNotes(_Model):
    questions: list[QAPair]
    assumptions: list[str]
    searches: list[SearchAttempt]
    funnel: Funnel
    postings_analysed: int
    postings_not_read: int
    notes: list[str]  # anything else the reader should know (fallbacks, fetch problems)


class EvidencePosting(_Model):
    """One posting behind the brief, as listed in its appendix. No ad text is republished."""

    ref: str  # "E1": newest first; the evidence set first, then postings cited only for their level
    id: str
    title: str
    employer: str | None
    place: str | None
    posted: datetime | None
    pay: str | None  # employer-disclosed pay only, e.g. "INR 600,000 - INR 800,000"
    url: str | None  # the ad on Adzuna (an https Adzuna link, tracking removed), else None
    in_evidence: bool  # False: the same job at another level, cited by the seniority fact only
    insights: list[int]  # the insight numbers (1-based) that rest on this posting


class AuditResult(_Model):
    """Every figure recomputed from the postings its ids point to (scout.evidence.audit)."""

    checked: int
    problems: list[str]


class Brief(_Model):
    """The market brief, as written to brief.json."""

    request: HiringRequest
    generated_at: datetime
    evidence_status: EvidenceStatus
    banner: str | None
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    written_by: str  # the model that wrote the words, or "template"
    market: MarketStats  # every figure the text uses, with the posting ids behind it
    # Defaults only so briefs saved by an earlier version still load (checkpoints, D19).
    evidence: list[EvidencePosting] = Field(default_factory=list)  # the appendix: postings insights rest on
    audit: AuditResult | None = None  # None only in briefs saved before the audit existed


class PlanItem(_Model):
    """One line of the draft hiring plan, with the brief's postings behind it."""

    text: str
    evidence: str = ""  # "E3, E7", "all 45 evidence postings (E1-E45)", or "" when no posting is cited


class HiringPlan(_Model):
    """A draft hiring plan built from a finished brief (scout.hiring_plan): no LLM and no new figure,
    only the brief's own figures rearranged for the next step, setting up the role. A draft to check."""

    title: str
    titles_used: str  # the titles employers use most, e.g. "Data Analyst (14), Senior Data Analyst (9)"
    place: str
    work_mode: str
    pay: str
    must_haves: list[PlanItem]  # skills named by two or more employers, most named first
    nice_to_haves: list[PlanItem]  # further lead skills, then skills named by one employer only
    skills_note: (
        str  # how far to trust the skill lists, e.g. "directional: only 9 of 45 postings name a skill"
    )
    level: PlanItem
    outlook: PlanItem  # the label, what it means (the assessment's definition) and what follows for the plan
    caveats: list[str]  # the brief's banner and how much evidence the plan rests on
    based_on: str  # "45 evidence postings, brief of 2026-12-14"


# Every model that can appear inside graph state (checkpoint serializer allow-list).
STATE_MODELS: tuple[type[BaseModel], ...] = (
    RequestOverrides,
    RunPolicy,
    HiringRequest,
    Question,
    QAPair,
    SearchPlan,
    JobQuery,  # nested inside SearchPlan; listed too, so no type is ever blocked on reload
    Posting,
    Funnel,
    SearchAttempt,
    QueryResult,
    PostingReading,
    MarketStats,
    Count,
    TitleYield,
    SalaryBand,
    ConvertedPay,
    Preferences,
    Fact,
    Outlook,
    BriefFrame,
    InsightDraft,
    BriefDraft,
    Insight,
    Recommendations,
    HiringOutlook,
    RunNotes,
    EvidencePosting,
    AuditResult,
    Brief,
)
