"""The JobSource interface: where postings come from.

The graph and the search tool only ever talk to a JobSource, so the same run works
against the live Adzuna API or against responses recorded earlier (offline), which
is how development and tests stay within Adzuna's 25 test calls (D17).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from scout.models import Posting

PAGE_SIZE = 50  # Adzuna's real maximum: 100 is silently capped to 50 (measured)


@dataclass(frozen=True)
class SourceQuery:
    """One page of one title search. Everything here is validated before it is built."""

    country: str  # one of the 19 Adzuna markets
    title: str
    match: Literal["title", "keywords"]
    where: str
    scope: Literal["city", "region", "country"]
    max_days_old: int
    page: int = 1
    # Which run is asking (the graph's thread id). Not part of the search itself: a live
    # source uses it to keep the call budget per run and to replay, on resume, pages this
    # run already paid for.
    run_id: str | None = None


@dataclass(frozen=True)
class SearchPage:
    total_matches: int  # matches in the whole window, not just this page
    postings: list[Posting] = field(default_factory=list)


class JobSource(Protocol):
    name: str  # shown in the run notes, e.g. "Adzuna API (live)"

    def search(self, query: SourceQuery) -> SearchPage:
        """Return one page, or raise a JobSourceError (see scout.errors)."""
        ...
