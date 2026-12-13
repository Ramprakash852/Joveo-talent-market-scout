"""Pydantic models: the data that flows through the agent.

Kept in ONE importable module on purpose. LangGraph checkpoints record each
object's class path, so moving or renaming these classes would break
`scout resume` for runs saved earlier.

Every model stored in graph state must be listed in STATE_MODELS, the
checkpoint serializer's allow-list. A model missing from that explicit list is
BLOCKED when a checkpoint is loaded and comes back as a plain dict (verified):
a fresh run works, but a resumed run breaks. A test checks the list is complete.

The file grows phase by phase. Phase 4 holds the run inputs, the run policy
and the posting/funnel types that the routing functions read.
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


class RunPolicy(_Model):
    """Thresholds for one run, copied from Settings into state when the run starts.

    Routing functions only see state, so the numbers they compare against
    live here. Saving them in the checkpoint also means a resumed run uses
    exactly the thresholds it started with, and the brief can print them.
    """

    max_clarification_rounds: int = Field(default=2, ge=0, le=3)
    min_relevant_postings: int = Field(default=30, ge=1)
    max_broaden_attempts: int = Field(default=2, ge=0, le=2)  # the assessment allows at most two
    batch_size: int = Field(default=20, ge=1, le=50)
    min_disclosed_salaries: int = Field(default=3, ge=1)
    max_brief_attempts: int = Field(default=2, ge=1, le=3)


class Posting(_Model):
    """One job ad after normalization. Source-neutral: Phase 7 maps Adzuna fields onto it."""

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
    salary_is_predicted: bool = False  # True = Adzuna's own estimate, NOT disclosed by the employer
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    source: str = "adzuna"
    matched_query: str | None = None


class Funnel(_Model):
    """How many postings survived each step. Printed in the brief's run notes."""

    fetched: int = 0
    unique: int = 0
    relevant_prescreen: int = 0  # cheap title check; drives the "enough postings?" decision
    relevant_llm: int | None = None  # set after the LLM reads each posting
    with_disclosed_salary: int | None = None


# Every model that can appear inside graph state (checkpoint serializer allow-list).
STATE_MODELS: tuple[type[BaseModel], ...] = (
    RequestOverrides,
    RunPolicy,
    HiringRequest,
    Question,
    QAPair,
    Posting,
    Funnel,
)
