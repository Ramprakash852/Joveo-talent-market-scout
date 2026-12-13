"""The planning guardrails and the review merge, as pure functions."""

from __future__ import annotations

import inspect

import pydantic
import pytest
from langchain_core.messages import AIMessage

from scout.models import HiringRequest, JobQuery, PlanReview, RunPolicy, SearchCall, SearchPlan
from scout.nodes.search import (
    PlanError,
    apply_review,
    check_plan_call,
    fallback_plan,
    plan_message,
    same_place,
    validate_plan,
)
from scout.prompts import plan_messages
from scout.tools import SEARCH_TOOL, search_jobs

POLICY = RunPolicy(max_queries=3, max_days_old=30, target_postings=150)


def request(role="Data Analyst", location="Bangalore", country="in", scope="city") -> HiringRequest:
    return HiringRequest(
        role=role, location=location, location_scope=scope, country_code=country, currency="INR"
    )


REQUEST = request()


def call(titles, where="Bangalore", match="title"):
    return {"queries": [{"title": t, "match": match} for t in titles], "where": where}


def titles(proposed, req=REQUEST, policy=POLICY):
    plan, notes = validate_plan(proposed, req, policy)
    return plan.titles(), notes


# --- validate_plan: titles ---------------------------------------------------------------
def test_a_good_plan_passes_unchanged():
    plan, notes = validate_plan([call(["Data Analyst", "Reporting Analyst"])], REQUEST, POLICY)
    assert plan.titles() == ["Data Analyst", "Reporting Analyst"] and notes == []
    assert (plan.where, plan.scope, plan.max_days_old, plan.target_postings) == ("Bangalore", "city", 30, 150)


def test_the_requested_role_comes_first_and_every_first_search_matches_on_the_title():
    plan, notes = validate_plan(
        [call(["Reporting Analyst", "Data Analyst"], match="keywords")], REQUEST, POLICY
    )
    assert plan.titles() == ["Data Analyst", "Reporting Analyst"]
    assert {q.match for q in plan.queries} == {"title"}
    assert notes == []


def test_missing_role_is_added_and_noted():
    got, notes = titles([call(["Reporting Analyst"])])
    assert got == ["Data Analyst", "Reporting Analyst"]
    assert notes == ["Added the requested role 'Data Analyst' as the first search"]


def test_variants_that_only_add_words_are_dropped_as_repeats():
    # Titles match when ALL their words appear, so these return a subset of "Data Analyst".
    got, notes = titles(
        [call(["Data Analyst", "Business Data Analyst", "Analyst Data", "Staff Data Analyst"])]
    )
    assert got == ["Data Analyst"]
    assert "Business Data Analyst (already covered by 'Data Analyst')" in notes[0]


def test_other_seniority_levels_are_dropped_but_title_words_are_not_seniority():
    got, notes = titles([call(["Senior Reporting Analyst", "Jr. BI Analyst"])])
    assert got == ["Data Analyst"]
    assert "another seniority level" in notes[0]
    nurse = request("Registered Nurse", "Sydney", "au")
    assert titles([call(["Registered Nurse", "Staff Nurse"], "Sydney")], nurse)[0] == [
        "Registered Nurse",
        "Staff Nurse",
    ]


def test_a_role_with_a_level_keeps_its_synonyms_but_not_other_levels_or_broader_titles():
    # Found by the live eval: "Resident Doctor" is the UK's current name for "Junior Doctor".
    doctor = request("Junior Doctor", "London", "gb")
    proposed = [call(["Resident Doctor", "Trainee Doctor", "Doctor", "Senior Doctor"], "London")]
    got, notes = titles(proposed, doctor, RunPolicy(max_queries=5))
    assert got == ["Junior Doctor", "Resident Doctor", "Trainee Doctor"]
    assert notes[0] == "Left out titles for another seniority level: Senior Doctor"
    assert notes[1] == "Left out titles broader than the requested role: Doctor"
    assert notes[2] == "Added the requested role 'Junior Doctor' as the first search"


def test_a_broader_title_is_dropped():
    got, notes = titles([call(["Data Analyst", "Analyst"])])
    assert got == ["Data Analyst"] and "broader than the requested role: Analyst" in notes[0]


def test_seniority_is_recognised_with_accents_and_in_other_languages():
    br = HiringRequest(role="Analista de Dados", location="São Paulo", country_code="br", currency="BRL")
    got, _ = titles(
        [call(["Analista de Dados Sênior", "Estagiário de Dados", "Analista de BI"], "São Paulo")], br
    )
    assert got == ["Analista de Dados", "Analista de BI"]


def test_cpp_and_csharp_stay_different_titles():
    dev = request("C++ Developer", "Berlin", "de")
    assert titles([call(["C++ Developer", "C# Developer"], "Berlin")], dev)[0] == [
        "C++ Developer",
        "C# Developer",
    ]


def test_work_modes_and_unusable_entries_are_not_titles():
    got, notes = titles([call(["Data Analyst", "Data Analyst Remote", "---", "x" * 200])])
    assert got == ["Data Analyst"]
    assert "not job titles" in notes[0]


def test_queries_over_the_cap_are_noted():
    got, notes = titles([call(["Data Analyst", "Reporting Analyst", "BI Analyst", "Insights Analyst"])])
    assert got == ["Data Analyst", "Reporting Analyst", "BI Analyst"]
    assert notes == ["Left out titles over the limit of 3: Insights Analyst"]


def test_parallel_calls_are_merged_and_a_broken_one_is_skipped():
    proposed = [call(["Data Analyst"]), {"queries": "not a list"}, call(["Reporting Analyst"])]
    assert titles(proposed)[0] == ["Data Analyst", "Reporting Analyst"]


@pytest.mark.parametrize("bad", [[], [{"queries": "x"}], [{**call(["x"]), "salary": 10}]])
def test_no_usable_call_is_a_plan_error(bad):
    with pytest.raises(PlanError):
        validate_plan(bad, REQUEST, POLICY)


# --- validate_plan: place ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("proposed", "requested", "same"),
    [
        ("Bangalore, Karnataka", "Bangalore", True),  # more precise: accepted
        ("bangalore", "Bangalore", True),
        ("São Paulo", "Sao Paulo", True),
        ("Austin, Texas", "Texas", False),  # narrowed a region to a city
        ("York", "New York", False),
        ("Mumbai", "Bangalore", False),
        ("", "Bangalore", False),
    ],
)
def test_same_place(proposed, requested, same):
    assert same_place(proposed, requested) is same


def test_a_narrowed_or_different_place_is_replaced_and_noted():
    texas = request("Software Engineer", "Texas", "us", "region")
    plan, notes = validate_plan([call(["Software Engineer"], "Austin, Texas")], texas, POLICY)
    assert (plan.where, plan.scope) == ("Texas", "region")
    assert notes == ["Searching 'Texas' as requested (the planner suggested 'Austin, Texas')"]


def test_fallback_plan_searches_the_role_where_asked():
    plan = fallback_plan(REQUEST, POLICY)
    assert (plan.titles(), plan.where, plan.max_days_old, plan.target_postings) == (
        ["Data Analyst"],
        "Bangalore",
        30,
        150,
    )


# --- check_plan_call (runs inside the LLM chain) --------------------------------------------
def test_check_plan_call_rejects_missing_or_malformed_calls():
    with pytest.raises(PlanError):
        check_plan_call(AIMessage(content="", tool_calls=[{"name": "other", "args": {}, "id": "1"}]))
    with pytest.raises(pydantic.ValidationError):
        check_plan_call(
            AIMessage(content="", tool_calls=[{"name": SEARCH_TOOL, "args": {"where": "x"}, "id": "1"}])
        )
    check_plan_call(AIMessage(content="", tool_calls=[{"name": SEARCH_TOOL, "args": call(["A"]), "id": "1"}]))


# --- apply_review ----------------------------------------------------------------------------
PLAN = fallback_plan(REQUEST, POLICY)


def test_empty_review_is_an_approval():
    plan, notes = apply_review(PLAN, PlanReview(), POLICY)
    assert plan is PLAN and notes == ["Search plan reviewed and approved by the user"]


def test_review_edits_are_applied_and_described():
    review = PlanReview(
        titles=["Data Analyst", " BI  Analyst ", ""], where="Bengaluru", scope="region", max_days_old=60
    )
    plan, notes = apply_review(PLAN, review, POLICY)
    assert (plan.titles(), plan.where, plan.scope, plan.max_days_old) == (
        ["Data Analyst", "BI Analyst"],
        "Bengaluru",
        "region",
        60,
    )
    assert notes == [
        "Search plan edited by the user (titles: Data Analyst, BI Analyst; place: Bengaluru; scope: region; "
        "window: last 60 days)"
    ]


def test_extra_titles_are_cut_and_said():
    plan, notes = apply_review(PLAN, PlanReview(titles=["A1", "B1", "C1", "D1"]), POLICY)
    assert plan.titles() == ["A1", "B1", "C1"] and "only the first 3 titles kept" in notes[0]


def test_a_retyped_title_keeps_its_match():
    keyword_plan = PLAN.model_copy(update={"queries": [JobQuery(title="Data Analyst", match="keywords")]})
    plan, _ = apply_review(keyword_plan, PlanReview(titles=["data analyst", "BI Analyst"]), POLICY)
    assert [q.match for q in plan.queries] == ["keywords", "title"]


def test_blank_edits_are_no_edits():
    review = PlanReview(where="   ", titles=["  ", ""])
    assert (review.where, review.titles) == (None, None)
    assert apply_review(PLAN, review, POLICY)[0] is PLAN


def test_review_only_accepts_the_offered_windows():
    with pytest.raises(pydantic.ValidationError):
        PlanReview(max_days_old=45)


# --- The tool call and the tool ----------------------------------------------------------------
def test_plan_message_carries_only_the_model_facing_arguments():
    message = plan_message(PLAN, attempt=0)
    tool_call = message.tool_calls[0]
    assert (message.id, tool_call["id"], tool_call["name"]) == (
        "search-plan-0",
        "search-plan-0-call",
        SEARCH_TOOL,
    )
    assert tool_call["args"] == {
        "queries": [{"title": "Data Analyst", "match": "title"}],
        "where": "Bangalore",
    }


def test_plan_message_needs_an_explicit_attempt():  # a broadened search must not replace attempt 0
    parameter = inspect.signature(plan_message).parameters["attempt"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is inspect.Parameter.empty


def test_the_tool_arguments_are_exactly_the_models_decision():
    assert (
        set(search_jobs.tool_call_schema.model_fields) == set(SearchCall.model_fields) == {"queries", "where"}
    )
    assert set(SearchPlan.model_fields) - set(SearchCall.model_fields) == {
        "scope",
        "max_days_old",
        "target_postings",
        "max_calls",
        "first_pages",
    }


def test_planning_prompt_explains_title_matching_and_carries_the_request_as_data():
    system, human = plan_messages(REQUEST, POLICY)
    assert "up to 3 job titles" in system.content and "in India" in system.content
    assert "ALL the words" in system.content and "max_days_old" not in system.content
    assert "<request>\nrole: Data Analyst\nlocation: Bangalore (city, India)" in human.content
