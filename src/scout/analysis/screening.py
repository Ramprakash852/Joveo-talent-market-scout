"""Screening the collected postings, in pure functions with no LLM (D58, D59).

Python counts and guarantees; the LLM (analysis nodes) judges relevance. So nothing here removes a
posting from the analysis except a repost (the same ad posted twice), and the title check
only COUNTS: it decides whether to search again, never what the LLM gets to read.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from rapidfuzz import fuzz

from scout.analysis.postings import fold, levels, title_matches, words
from scout.models import Posting, Seniority

# Snippets of real reposts scored 98-100; different ads with the same title, company and place
# scored 69 and 44 (measured on 230 recorded results). Any threshold from 70 to 95 gives the
# same result, so 90 is not a knife edge.
REPOST_SIMILARITY = 90
_ABBREVIATIONS = {"sr": "senior", "snr": "senior", "jr": "junior"}
# Which title levels a requested seniority accepts. A title with no level word always counts.
_ACCEPTS: dict[str, frozenset[str]] = {
    "entry": frozenset({"entry"}),
    "mid": frozenset({"mid"}),
    "senior": frozenset({"senior"}),
    "lead": frozenset({"senior"}),  # "Lead" itself is not a level word: "Lead Generation" is a job
}


def title_key(title: str) -> frozenset[str]:
    """A title's words, with 'Sr.' and 'Senior' the same: 'Sr. Analyst - Account to Report'
    and 'Senior Analyst Account to Report' were one ad posted twice (measured)."""
    return frozenset(_ABBREVIATIONS.get(w, w) for w in words(title))


def _preference(posting: Posting) -> tuple:
    """Which copy of a repost to keep: one with a salary the employer disclosed (only 9 of 163
    Indian postings have one, and in one measured pair only the OLDER copy did), then the
    newest, then the smallest id."""
    disclosed = not posting.salary_is_predicted and (posting.salary_min or posting.salary_max) is not None
    newest = -posting.created.timestamp() if posting.created else math.inf
    return (not disclosed, newest, posting.id)


def place_key(posting: Posting) -> str:
    """Where an ad is, down to the city: the same ad was listed once as 'Bangalore, Karnataka'
    and once as 'Richmond Town, Bangalore' (measured), but both area paths start with
    India > Karnataka > Bangalore. Without a 3-level path, the location text."""
    if len(posting.area) >= 3:
        return " > ".join(fold(a).strip() for a in posting.area[:3])
    return fold(posting.location or "").strip()


def mark_reposts(postings: Iterable[Posting]) -> list[Posting]:
    """Every posting, in the same order, with `repost_of` set on extra copies of the same ad.

    The same ad means: the same title words, company and place (place_key), AND both
    snippets at least REPOST_SIMILARITY% alike. The snippet is only compared inside that
    key, never on its own: Adzuna's 500-character snippets are mostly employer boilerplate,
    so different jobs at one company look 95% alike. A posting with no company, location or snippet is
    never merged (rapidfuzz scores two empty strings as 100).

    Recomputed from scratch over the whole collection after every search: the result does
    not depend on the order postings arrived in, and running it twice changes nothing.
    """
    result = {p.id: p.model_copy(update={"repost_of": None}) for p in postings}
    groups: dict[tuple, list[Posting]] = defaultdict(list)
    for posting in result.values():
        key = (title_key(posting.title), fold(posting.company or "").strip(), place_key(posting))
        if all(key) and posting.description:
            groups[key].append(posting)
    for group in groups.values():
        kept: list[Posting] = []
        for posting in sorted(group, key=_preference):
            original = next(
                (k for k in kept if fuzz.ratio(k.description, posting.description) >= REPOST_SIMILARITY), None
            )
            if original is None:
                kept.append(posting)
            else:
                result[posting.id] = posting.model_copy(update={"repost_of": original.id})
    return list(result.values())


def matches_search(posting: Posting, titles: Iterable[str], seniority: Seniority) -> bool:
    """The quick check behind "enough postings?" (D59): the title contains every word of one
    approved title (in any order, as Adzuna searches), and names no other seniority level
    than the one requested. It only counts: every distinct posting still goes to the LLM."""
    matched = [title for title in titles if title_matches(title, posting.title)]
    if not matched:
        return False
    if seniority == "any":
        return True
    # A level word that belongs to the job itself is not the posting's seniority:
    # 'Graduate Recruiter' names 'graduate' because that is the job.
    named = levels(posting.title) - frozenset().union(*(levels(title) for title in matched))
    return not named or bool(named & _ACCEPTS[seniority])


def region_of(postings: Iterable[Posting]) -> str | None:
    """The region most postings found are in, from Adzuna's own area path
    (['India', 'Karnataka', 'Bangalore'] -> 'Karnataka'). Ties go alphabetically.
    None when no posting has one (e.g. nothing was found)."""
    counts = Counter(
        p.area[1].strip() for p in postings if p.repost_of is None and len(p.area) >= 2 and p.area[1].strip()
    )
    if not counts:
        return None
    most = max(counts.values())
    return min(name for name, n in counts.items() if n == most)
