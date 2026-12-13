"""Phase 8 screening: reposts, the "enough postings?" title check, and the region of a search.

Fixtures are written by hand to copy the measured cases (no recorded Adzuna data in the repo).
"""

from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from scout.analysis.screening import mark_reposts, matches_search, region_of, title_key
from scout.models import Posting

BOILERPLATE = (
    "At Acme, we believe data changes lives. Our teams across the world build products that millions "
    "of people use every day, and every person here makes that happen. "
)


def ad(i, title="Data Analyst", company="Acme", location="Bangalore, Karnataka", text="", **extra):
    """A posting; by default every ad has the same employer boilerplate plus its own text."""
    return Posting(
        id=str(i),
        title=title,
        company=company,
        location=location,
        description=BOILERPLATE + text,
        created=extra.pop("created", datetime(2026, 12, 10 - i % 9, tzinfo=UTC)),
        **extra,
    )


def reposts(postings):
    return {p.id: p.repost_of for p in mark_reposts(postings) if p.repost_of}


# --- Reposts ---------------------------------------------------------------------------------
def test_the_same_ad_posted_twice_is_one_ad():
    first = ad(1, text="You will build dashboards in SQL.", created=datetime(2026, 12, 9, tzinfo=UTC))
    again = ad(2, text="You will build dashboards in SQL.", created=datetime(2026, 12, 10, tzinfo=UTC))
    assert reposts([first, again]) == {"1": "2"}  # the newer copy is kept


def test_two_different_ads_with_the_same_title_are_two_ads():
    """Like the measured pair that scored 69: shared boilerplate, a different job (76.5 here)."""
    intro = "At Acme we build bridges and roads. You will design "
    one = Posting(
        id="1",
        title="Structural Engineer",
        company="Acme",
        location="Pune",
        description=intro + "steel structures for highway projects and review drawings with the team.",
    )
    other = one.model_copy(
        update={
            "id": "2",
            "description": intro + "concrete foundations for rail projects and write site reports "
            "for the team.",
        }  # fmt: skip
    )
    assert reposts([one, other]) == {}


def test_boilerplate_never_merges_different_jobs():
    """Measured trap: snippets are mostly employer boilerplate, so different jobs at one company
    look 95% alike. The title must match before the snippet is even compared."""
    jobs = [
        ad(1, "Senior Analyst, Reporting"),
        ad(2, "Senior Analyst, Data Automation"),
        ad(3, "Account to Report"),
    ]
    assert reposts(jobs) == {}


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Sr. Analyst - Account to Report", "Senior Analyst Account to Report"),
        ("Operations - Reporting – Analyst", "Operations - Reporting - Analyst"),  # en dash vs hyphen
        ("Data Analyst", "data analyst"),
    ],
)
def test_title_spelling_does_not_hide_a_repost(first, second):
    assert reposts([ad(1, first), ad(2, second)]) != {}


def test_other_levels_are_never_merged():
    assert reposts([ad(1, "Data Analyst"), ad(2, "Senior Data Analyst")]) == {}
    assert reposts([ad(1, "VP, Data"), ad(2, "AVP, Data")]) == {}


@pytest.mark.parametrize(
    "missing",
    [{"company": None}, {"location": None}, {"description": ""}],
)
def test_nothing_is_merged_without_a_company_location_or_snippet(missing):
    """rapidfuzz scores two empty strings as 100, so an empty snippet must never be compared."""
    one = ad(1).model_copy(update=missing)
    two = ad(2).model_copy(update=missing)
    assert reposts([one, two]) == {}


def test_the_copy_with_a_disclosed_salary_is_kept_even_if_older():
    older = ad(1, created=datetime(2026, 12, 1, tzinfo=UTC), salary_min=1_600_000, salary_is_predicted=False)
    newer = ad(2, created=datetime(2026, 12, 9, tzinfo=UTC))
    estimate = ad(3, created=datetime(2026, 12, 10, tzinfo=UTC), salary_min=900_000, salary_is_predicted=True)
    assert reposts([newer, estimate, older]) == {"2": "1", "3": "1"}


def test_the_result_does_not_depend_on_order_and_a_second_pass_changes_nothing():
    postings = [ad(i, text="Same role, same team.") for i in range(6)] + [ad(9, "Data Engineer")]
    expected = mark_reposts(postings)
    for seed in range(5):
        shuffled = postings[:]
        random.Random(seed).shuffle(shuffled)
        assert {p.id: p.repost_of for p in mark_reposts(shuffled)} == {p.id: p.repost_of for p in expected}
    assert mark_reposts(expected) == expected
    assert [p.id for p in expected] == [p.id for p in postings]  # same order as given


def test_a_stale_mark_is_recomputed():
    alone = ad(1).model_copy(update={"repost_of": "gone"})  # its original was not collected this time
    assert mark_reposts([alone])[0].repost_of is None


def test_title_key():
    assert title_key("Sr. Data Analyst") == title_key("Senior Data Analyst") == {"senior", "data", "analyst"}


# --- The "enough postings?" title check ----------------------------------------------------------
@pytest.mark.parametrize(
    ("title", "counts"),
    [
        ("Data Analyst", True),
        ("Analyst, Data & Reporting", True),  # all words, any order, as Adzuna searches
        ("Reporting Analyst - Finance", True),  # an approved variant
        ("Record to Report Analyst", False),  # Adzuna's word-stem match: not our words
        ("Data Engineer", False),
    ],
)
def test_a_posting_counts_when_its_title_has_every_word_of_an_approved_title(title, counts):
    posting = Posting(id="1", title=title)
    assert matches_search(posting, ["Data Analyst", "Reporting Analyst"], "any") is counts


@pytest.mark.parametrize(
    ("seniority", "title", "counts"),
    [
        ("any", "Senior Data Analyst", True),
        ("entry", "Senior Data Analyst", False),  # names only another level
        ("entry", "Junior Data Analyst", True),
        ("entry", "Data Analyst", True),  # no level word: always counts
        ("senior", "Sr. Data Analyst", True),
        ("senior", "Data Analyst Intern", False),
        ("lead", "Senior Data Analyst", True),
        ("mid", "Senior Data Analyst", False),
    ],
)
def test_a_title_naming_another_level_does_not_count(seniority, title, counts):
    assert matches_search(Posting(id="1", title=title), ["Data Analyst"], seniority) is counts


# --- The region of a search --------------------------------------------------------------------
def place(i, *area, repost_of=None):
    return Posting(id=str(i), title="Data Analyst", area=list(area), repost_of=repost_of)


def test_the_region_is_where_most_postings_are():
    postings = [place(1, "US", "Texas", "Travis County"), place(2, "US", "Texas"), place(3, "US", "Ohio")]
    assert region_of(postings) == "Texas"


def test_region_ties_go_alphabetically_and_reposts_do_not_vote():
    postings = [place(1, "US", "Texas"), place(2, "US", "Ohio"), place(3, "US", "Texas", repost_of="1")]
    assert region_of(postings) == "Ohio"


def test_no_region_without_a_second_area_level():
    assert region_of([place(1, "US"), place(2)]) is None
    assert region_of([]) is None


def test_a_nearly_identical_copy_merges_and_another_city_does_not():
    text = "You will build dashboards in SQL and Python for the finance team every week."
    edited = text.replace("every week", "each week")  # ~95% alike: a lightly edited repost
    assert reposts([ad(1, text=text), ad(2, text=edited)]) != {}
    in_pune = ad(3, text=text, location="Pune, Maharashtra")
    assert reposts([ad(1, text=text), in_pune]) == {}  # same ad text, another city: two openings


def test_the_same_ad_at_city_and_neighbourhood_level_is_one_ad():
    """Measured: one ad listed as 'Bangalore, Karnataka' and as 'Richmond Town, Bangalore'."""
    city = ad(1, location="Bangalore, Karnataka", area=["India", "Karnataka", "Bangalore"])
    street = ad(
        2, location="Richmond Town, Bangalore", area=["India", "Karnataka", "Bangalore", "Richmond Town"]
    )
    assert reposts([city, street]) != {}


@pytest.mark.parametrize("seniority", ["entry", "mid", "senior", "lead"])
def test_a_level_word_that_is_part_of_the_job_is_not_a_seniority(seniority):
    posting = Posting(id="1", title="Graduate Recruiter")
    assert matches_search(posting, ["Graduate Recruiter"], seniority) is True
    senior = Posting(id="2", title="Senior Graduate Recruiter")
    assert matches_search(senior, ["Graduate Recruiter"], seniority) is (seniority in ("senior", "lead"))
