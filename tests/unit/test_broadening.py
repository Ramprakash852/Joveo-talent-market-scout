"""Phase 8 broadening ladder: what "search again" means, tested as pure functions."""

from __future__ import annotations

import itertools

import pytest

from scout.broadening import can_widen, is_widen_note, next_search, titles_to_repeat
from scout.models import HiringRequest, JobQuery, Posting, QueryResult, RunPolicy, SearchAttempt, SearchPlan

POLICY = RunPolicy(min_relevant_postings=30, broaden_days_old=60, broaden_max_calls=2)
REQUEST = HiringRequest(role="Data Analyst", location="Austin", country_code="us", currency="USD")
IN_TEXAS = [Posting(id=str(i), title="Data Analyst", area=["US", "Texas", "Travis County"]) for i in range(3)]


def plan(scope="city", days=30, where="Austin", titles=("Data Analyst",)):
    return SearchPlan(
        queries=[JobQuery(title=t, match="title") for t in titles],
        where=where,
        scope=scope,
        max_days_old=days,
        target_postings=150,
    )


def step(current, postings=(), attempts=()):
    return next_search(current, REQUEST, list(attempts), list(postings), POLICY, relevant=12)


def test_first_look_further_back_in_the_same_place():
    wider, note = step(plan())
    assert (wider.where, wider.scope, wider.max_days_old, wider.max_calls) == ("Austin", "city", 60, 2)
    assert note == "Only 12 postings matched the job titles (need 30): searched the last 60 days"


def test_every_broadening_note_is_recognised_as_a_search_decision():
    notes = [step(plan())[1], step(plan(days=60), IN_TEXAS)[1], step(plan(days=60), [])[1]]
    assert all(is_widen_note(n) for n in notes)
    assert not is_widen_note("Seniority: all levels (not specified)")
    assert not is_widen_note("Only Bangalore itself was searched")


def test_then_a_city_widens_to_the_region_of_the_postings_found():
    wider, note = step(plan(days=60), IN_TEXAS)
    assert (wider.where, wider.scope, wider.max_days_old) == ("Texas", "region", 60)
    assert "widened the area from Austin to Texas (the region of the postings found)" in note


def test_a_user_who_chose_a_long_window_goes_straight_to_the_place():
    wider, _ = step(plan(days=90), IN_TEXAS)
    assert (wider.scope, wider.max_days_old) == ("region", 90)  # the window never shrinks


def test_an_unknown_region_widens_to_the_country():
    wider, note = step(plan(days=60), [])
    assert (wider.where, wider.scope) == ("United States", "country")
    assert "(its region is not known)" in note


def test_a_region_that_is_the_city_itself_widens_to_the_country():
    london = [Posting(id="1", title="Data Analyst", area=["UK", "London", "Camden"])]
    wider, note = step(plan(days=60, where="London"), london)
    assert wider.scope == "country" and "(its region has the same name, London)" in note


def test_a_region_widens_to_the_country_and_the_country_is_the_last_step():
    wider, note = step(plan("region", 60, where="Texas"))
    assert (wider.where, wider.scope) == ("United States", "country")
    assert "from Texas to all of United States" in note
    assert step(plan("country", 60, where="United States")) is None


@pytest.mark.parametrize(
    ("scope", "days"), list(itertools.product(["city", "region", "country"], [30, 60, 90]))
)
def test_the_router_and_the_ladder_agree(scope, days):
    """can_widen (the router) must say yes exactly when next_search (the node) has a step."""
    current = plan(scope, days, where="United States" if scope == "country" else "Austin")
    assert can_widen(current, POLICY) is (step(current, IN_TEXAS) is not None)


def attempt(*results):
    return SearchAttempt(
        attempt=0,
        source="x",
        where="Austin",
        scope="city",
        max_days_old=30,
        queries=list(results),
        new_postings=0,
    )


def test_titles_that_found_nothing_are_not_paid_for_again():
    current = plan(titles=("Data Analyst", "BI Analyst", "Reporting Analyst", "MIS Analyst"))
    history = attempt(
        QueryResult(title="Data Analyst", match="title", total_matches=0),  # the role is kept anyway
        QueryResult(title="BI Analyst", match="title", total_matches=4),
        QueryResult(title="Reporting Analyst", match="title", skipped="target already reached"),
        QueryResult(title="MIS Analyst", match="title", total_matches=0),
    )
    kept, dropped = titles_to_repeat(current, [history])
    assert [q.title for q in kept] == ["Data Analyst", "BI Analyst", "Reporting Analyst"]
    assert dropped == {"MIS Analyst": "found nothing"}
    wider, note = step(current, attempts=[history])
    assert wider.titles() == ["Data Analyst", "BI Analyst", "Reporting Analyst"]  # what will really run
    assert note.endswith("; no longer searching 'MIS Analyst' (found nothing)")


def test_a_title_rejected_by_the_api_is_not_repeated():
    current = plan(titles=("Data Analyst", "BI Analyst"))
    history = attempt(
        QueryResult(title="Data Analyst", match="title", total_matches=3),
        QueryResult(title="BI Analyst", match="title", error="Adzuna rejected the search (HTTP 400)"),
    )
    assert titles_to_repeat(current, [history])[1] == {"BI Analyst": "rejected by the job API"}
    _, note = step(current, attempts=[history])
    assert note.endswith("; no longer searching 'BI Analyst' (rejected by the job API)")


def test_the_latest_result_of_a_title_decides():
    current = plan(titles=("Data Analyst", "BI Analyst"))
    found_later = [
        attempt(QueryResult(title="BI Analyst", match="title", total_matches=0)),
        attempt(QueryResult(title="BI Analyst", match="title", total_matches=2)),
    ]
    assert titles_to_repeat(current, found_later)[1] == {}


def test_the_window_step_starts_after_the_pages_the_shorter_window_returned():
    """Newest first: a 60-day search begins with the ads the 30-day search already returned."""
    current = plan(titles=("Data Analyst", "BI Analyst", "Reporting Analyst"))
    history = attempt(
        QueryResult(title="Data Analyst", match="title", total_matches=63),  # 2 pages: start at page 2
        QueryResult(title="BI Analyst", match="title", total_matches=120),  # 3 pages: start at page 3
        QueryResult(title="Reporting Analyst", match="title", total_matches=7),  # 1 page: page 1
    )
    wider, _ = step(current, attempts=[history])
    assert wider.first_pages == {"data analyst": 2, "bi analyst": 3}


def test_a_new_place_starts_at_page_one():
    history = attempt(QueryResult(title="Data Analyst", match="title", total_matches=63))
    wider, _ = step(plan(days=60), IN_TEXAS, [history])
    assert wider.scope == "region" and wider.first_pages == {}


def test_a_run_collects_at_most_350_postings_with_the_defaults():
    from scout.tools import max_postings_per_run

    assert max_postings_per_run(RunPolicy()) == 350  # (3 + 2 x 2 calls) x 50: at most 18 batches of 20
