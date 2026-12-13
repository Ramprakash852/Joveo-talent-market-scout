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

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Seniority = Literal["any", "entry", "mid", "senior", "lead"]
WorkMode = Literal["any", "onsite", "hybrid", "remote"]


class _Model(BaseModel):
    """Base for our own models: unknown fields are a bug, so reject them."""

    model_config = ConfigDict(extra="forbid")


class RequestOverrides(_Model):
    """Optional CLI flags. They always win over what the LLM parses from free text."""

    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. INR")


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
STATE_MODELS: tuple[type[BaseModel], ...] = (RequestOverrides, RunPolicy, Posting, Funnel)
