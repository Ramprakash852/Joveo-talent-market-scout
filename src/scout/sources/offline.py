"""Offline job source: searches Adzuna responses recorded earlier, with no API calls.

Every live response is recorded (scrubbed) by AdzunaSource, so the corpus grows as
the agent is used. Searching it follows Adzuna's rules as closely as we can measure:
- title match: every word of the title, in any order (title_only); keywords: anywhere;
- place: the city or region name appears in the posting's location or its area path;
  a country-wide search takes everything recorded for that country;
- window: "last N days" counts back from when each posting was recorded, not from today
  (old recordings would always come back empty) and not from the newest recording of
  the country (one new recording would empty every older search);
- newest first, 50 per page.
A malformed recording or result is skipped with a warning, never fatal.
It is a stand-in for development, tests and demos, and says so in the run notes.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scout.analysis.postings import fold, title_matches, words
from scout.models import Posting
from scout.sources.adzuna import normalize_results
from scout.sources.base import PAGE_SIZE, SearchPage, SourceQuery

log = logging.getLogger(__name__)

_OLDEST = datetime.min.replace(tzinfo=UTC)


def saved_searches(directory: Path) -> list[tuple[str, str, str]]:
    """(title, place, country code) of every search saved in the recordings, so a person can see
    what an offline run can replay. Any other search finds only the saved ads that happen to match."""
    found: set[tuple[str, str, str]] = set()
    for path in directory.glob("*/*.json") if directory.exists() else []:
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
            params, country = meta["params"], meta["country"]
            title, where = params.get("title_only") or params.get("what"), params.get("where")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if all(isinstance(v, str) and v.strip() for v in (title, where, country)):
            found.add((" ".join(title.split()), " ".join(where.split()), country.strip().lower()))
    return sorted(found, key=lambda s: (s[2], s[0].casefold(), s[1].casefold()))


class OfflineSource:
    """Replays recordings from a directory (one JSON file per recorded Adzuna page)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        # country -> posting id -> (posting, when it was recorded); the newest recording wins
        self._corpus: dict[str, dict[str, tuple[Posting, datetime]]] = {}
        newest = self._load()
        self.name = f"offline recordings ({newest:%Y-%m-%d})" if newest else "offline recordings (none found)"

    def _load(self) -> datetime | None:
        newest: datetime | None = None
        for path in sorted(self.directory.glob("*/*.json")) if self.directory.exists() else []:
            try:
                country, fetched, results = self._read(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                log.warning("skipping unreadable recording %s", path.name)
                continue
            corpus = self._corpus.setdefault(country, {})
            for posting in normalize_results(results):
                known = corpus.get(posting.id)
                if known is None or fetched >= known[1]:
                    corpus[posting.id] = (posting, fetched)
            newest = max(fetched, newest or fetched)
        return newest

    @staticmethod
    def _read(path: Path) -> tuple[str, datetime, list]:
        record = json.loads(path.read_text(encoding="utf-8"))
        meta, payload = record["meta"], record["payload"]
        country, fetched = meta["country"], datetime.fromisoformat(meta["fetched_at"])
        results = payload["results"] if isinstance(payload, dict) else None
        if not isinstance(country, str) or not isinstance(results, list):
            raise ValueError("not a recorded search page")
        if not 2000 <= fetched.year <= 2100:  # also keeps the window arithmetic in range
            raise ValueError("implausible recording time")
        return country, (fetched if fetched.tzinfo else fetched.replace(tzinfo=UTC)), results

    def search(self, query: SourceQuery) -> SearchPage:
        window = timedelta(days=query.max_days_old)
        matches: list[Posting] = []
        for posting, fetched in self._corpus.get(query.country, {}).values():
            if (posting.created is None or posting.created >= fetched - window) and self._matches(
                posting, query
            ):
                matches.append(posting.model_copy(update={"matched_query": query.title}))
        matches.sort(key=lambda p: (p.created or _OLDEST, p.id), reverse=True)
        start = (query.page - 1) * PAGE_SIZE
        return SearchPage(total_matches=len(matches), postings=matches[start : start + PAGE_SIZE])

    @staticmethod
    def _matches(posting: Posting, query: SourceQuery) -> bool:
        if query.match == "title":
            found = title_matches(query.title, posting.title)
        else:
            found = words(query.title) <= words(f"{posting.title} {posting.description}")
        if not found:
            return False
        if query.scope == "country":
            return True
        # Whole place names only ("York" must not match "New York"): the area path, or a part of
        # the display name such as "Richmond Town, Bangalore".
        place = fold(query.where.split(",")[0]).strip()
        names = {fold(a).strip() for a in posting.area} | {
            fold(p).strip() for p in (posting.location or "").split(",")
        }
        return place in names
