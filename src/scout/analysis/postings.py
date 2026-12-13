"""Text helpers for job postings: cleaning, URL scrubbing and word matching.

Pure functions. The same word rules are used by the planner's guardrails and by
the offline job source, so "all words of a title, in any order" means exactly
the same thing everywhere (it is how Adzuna's title_only search behaves).
"""

from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TAG = re.compile(r"</?[A-Za-z][^<>]*>")  # a real tag; "<5 years" or "a < b > c" is text
_SPACES = re.compile(r"\s+")
_SURROGATE = re.compile("[\ud800-\udfff]")
_WORD = re.compile(r"[^\W_]+[+#]*")  # letters/digits, keeping "C++" and "C#" distinct from "C"
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "adref"}
# Seniority words, folded (no accents), mapped to a level family. Only clear markers:
# "Staff Nurse", "Head Chef" or "Lead Generation Specialist" are job titles, not seniority.
LEVEL_WORDS = {
    "senior": "senior", "sr": "senior", "snr": "senior",
    "junior": "entry", "jr": "entry", "graduate": "entry", "intern": "entry", "internship": "entry",
    "trainee": "entry", "apprentice": "entry", "praktikant": "entry", "werkstudent": "entry",
    "stagiaire": "entry", "stagiair": "entry", "becario": "entry", "estagiario": "entry",
    "stazysta": "entry", "tirocinante": "entry", "entrylevel": "entry",
    "pleno": "mid", "midlevel": "mid",
}  # fmt: skip


def clean_text(text: str | None) -> str:
    """Plain text: HTML entities decoded, tags removed, Adzuna's '&xa;' and literal '\\n' gone."""
    if not text:
        return ""
    # A lone surrogate (an emoji cut in half by Adzuna's 500-character snippet) is not valid
    # text: it would break encoding later (checkpoints, prompts). Replace it with U+FFFD.
    text = _SURROGATE.sub("�", str(text)).replace("&xa;", " ").replace("\\n", " ")
    # Real tags first, entities second: "Salary &lt;negotiable&gt;" is text written with
    # entities, and must not be decoded into something that looks like a tag and then deleted.
    # (Doubly-encoded markup would survive as text; none of 363 real results has any.)
    text = html.unescape(_TAG.sub(" ", text))
    return _SPACES.sub(" ", text.replace("\xa0", " ")).strip()


def scrub_url(url: str | None) -> str | None:
    """Drop tracking parameters. Adzuna puts the app id in utm_source (verified in the probe)."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
        query = [
            (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in _TRACKING
        ]
        return urlunsplit(parts._replace(query=urlencode(query)))
    except ValueError:  # a malformed link (e.g. "https://[broken/x") is dropped, never fatal
        return None


def fold(text: str) -> str:
    """Lower case without accents: 'Sênior' -> 'senior'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def words(text: str) -> frozenset[str]:
    """The set of words in a title; 'entry level' and 'mid-level' become single words."""
    folded = re.sub(r"\b(entry|mid)[\s-]+level\b", r"\1level", fold(text))
    return frozenset(_WORD.findall(folded))


def title_matches(query: str, title: str) -> bool:
    """True when every word of the query appears in the title, in any order (Adzuna title_only)."""
    wanted = words(query)
    return bool(wanted) and wanted <= words(title)


def levels(title: str) -> frozenset[str]:
    """The seniority families a title names: 'Sr. Data Analyst' -> {'senior'}; none -> empty."""
    return frozenset(LEVEL_WORDS[w] for w in words(title) if w in LEVEL_WORDS)


def place_head(place: str) -> str:
    return fold(place.split(",")[0]).strip()


def same_place(proposed: str, requested: str) -> bool:
    """The same place, possibly written more precisely: 'Bangalore, Karnataka' for 'Bangalore'.
    'Austin, Texas' for 'Texas' or 'York' for 'New York' are NOT the same place."""
    return bool(proposed.strip()) and place_head(proposed) == place_head(requested)
