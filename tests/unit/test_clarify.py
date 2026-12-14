"""The pure intake helpers: validation, question cleanup, answers, prompts."""

from __future__ import annotations

import typing

import pydantic
import pytest

from scout.models import (
    MARKETS,
    CountryCode,
    HiringRequest,
    ParsedRequest,
    ProposedQuestion,
    Question,
    RequestOverrides,
)
from scout.nodes.clarify import (
    answer_notes,
    answers_schema,
    build_request,
    default_assumptions,
    number_questions,
    resolve_answer,
    resolve_country,
    to_question,
)
from scout.prompts import assess_messages


def parsed(**overrides) -> ParsedRequest:
    base = dict(
        role="Data Analyst",
        location="Bangalore",
        location_scope="city",
        country_code="in",
        country_name="India",
        seniority=None,
        work_mode=None,
        currency=None,
    )
    return ParsedRequest(**{**base, **overrides})


def test_country_codes_and_markets_list_the_same_19_countries():
    assert set(typing.get_args(CountryCode)) == set(MARKETS)


def test_valid_request_gets_the_market_currency():
    request, problems = build_request(parsed(), RequestOverrides())
    assert problems == []
    assert (request.country_code, request.currency, request.seniority) == ("in", "INR", "any")


def test_uk_alias_is_accepted():
    request, _ = build_request(parsed(location="London", country_code="uk"), RequestOverrides())
    assert request.country_code == "gb"


def test_missing_role_and_location_are_both_reported():
    request, problems = build_request(parsed(role=None, location=" "), RequestOverrides())
    assert request is None
    assert [p.topic for p in problems] == ["role", "location"]


def test_unsupported_country_blocks_the_search():
    request, problems = build_request(
        parsed(location="Dublin", country_code="ie", country_name="Ireland"), RequestOverrides()
    )
    assert request is None
    assert "Ireland" in problems[0].text


def test_flags_override_parsed_values_and_stated_currency_is_kept():
    request, _ = build_request(parsed(seniority="mid", currency="usd"), RequestOverrides(seniority="lead"))
    assert (request.seniority, request.currency) == ("lead", "USD")


def test_llm_question_is_cleaned_up():
    q = to_question(
        ProposedQuestion(
            topic="role", reason="r", question=" Which? ", options=["A", "A", " B ", ""], default="Z"
        )
    )
    assert (q.text, q.options, q.default) == ("Which?", ["A", "B"], "A")  # default forced into the options


def test_one_question_per_topic_and_validation_wins():
    validation = Question(id="", topic="location", text="Where is the role based?")
    from_llm = [
        Question(id="", topic="location", text="What is the location for this role?"),  # duplicate topic
        Question(id="", topic="role", text="What type of analyst?"),
    ]
    kept = number_questions([validation, *from_llm])
    assert [(q.id, q.text) for q in kept] == [
        ("q1", "Where is the role based?"),
        ("q2", "What type of analyst?"),
    ]


KIND = Question(id="q1", topic="role", text="Which kind?", options=["Software", "Civil"], default="Software")


def test_empty_or_skip_answer_uses_the_default_and_keeps_what_was_offered():
    qa = resolve_answer(KIND, "  ", 1)
    assert (qa.answer, qa.used_default, qa.options, qa.default) == (
        "Software",
        True,
        ["Software", "Civil"],
        "Software",
    )
    assert resolve_answer(KIND, "skip", 1).used_default is True
    assert (resolve_answer(KIND, "Civil", 1).answer, resolve_answer(KIND, "Civil", 1).used_default) == (
        "Civil",
        False,
    )


def test_a_number_picks_an_option_in_every_ui():
    assert resolve_answer(KIND, "2", 1).answer == "Civil"
    assert resolve_answer(KIND, "7", 1).answer == "7"  # out of range: kept as text, not a crash


def test_skip_words_without_a_default_mean_no_answer():
    q = Question(id="q1", topic="role", text="Which role?")
    assert resolve_answer(q, "", 1).answer == "(no answer)"
    assert resolve_answer(q, "skip", 1).answer == "(no answer)"  # not the literal word "skip"


def test_long_answers_are_capped():
    assert len(resolve_answer(KIND, "x" * 5000, 1).answer) == 200


def test_prompt_shows_options_default_and_answers_as_data():
    qa = [resolve_answer(KIND, "", 1)]
    first = assess_messages("Engineer, Texas", [], final=False)
    last = assess_messages("Engineer, Texas", qa, final=True)
    assert "<request>\nEngineer, Texas\n</request>" in first[-1].content
    assert "final round" not in first[-1].content
    assert "(options: Software / Civil; default: Software)" in last[-1].content  # what "the default" means
    assert "A: <answer>Software</answer> (no answer, so the default was used)" in last[-1].content
    assert "final round" in last[-1].content


def test_prompt_never_changes_for_identical_input():  # required for the LLM cache to hit
    assert assess_messages("x", [], final=False) == assess_messages("x", [], final=False)


@pytest.mark.parametrize(
    ("code", "name", "expected"),
    [
        ("IND", None, "in"),  # alpha-3
        ("U.S.", None, "us"),  # punctuation
        ("uk", None, "gb"),
        (None, "India", "in"),  # no code, but a name
        ("zz", "Germany", "de"),  # a bad code is rescued by the name
        ("ie", "Ireland", "ie"),  # real but unsupported: kept so the user is told why
        (None, None, None),  # nothing known
    ],
)
def test_country_resolution(code, name, expected):
    assert resolve_country(parsed(country_code=code, country_name=name)) == expected


def test_unknown_country_asks_which_country_not_that_we_dont_cover_it():
    request, problems = build_request(
        parsed(location="Springfield", country_code=None, country_name=None), RequestOverrides()
    )
    assert request is None
    assert problems[0].text == "Which country is Springfield in?"


def test_only_market_currencies_are_accepted():
    request, _ = build_request(parsed(currency="LPA"), RequestOverrides())  # a salary unit, not a currency
    assert request.currency == "INR"
    with pytest.raises(pydantic.ValidationError):
        RequestOverrides(currency="XYZ")


def test_an_unusable_stated_currency_still_records_the_default():
    request, _ = build_request(parsed(currency="Rs"), RequestOverrides())
    notes = default_assumptions(request, RequestOverrides(), parsed(currency="Rs"))
    assert "Currency: INR, the local currency of India" in notes


def test_default_matching_ignores_case():
    q = to_question(
        ProposedQuestion(
            topic="role", reason="r", question="Which?", options=["Software", "Civil"], default="civil"
        )
    )
    assert q.default == "Civil"  # not silently replaced by the first option


@pytest.mark.parametrize("dont_know", ["not sure", "IDK", "don't know.", "no idea"])
def test_dont_know_means_use_the_default(dont_know):
    qa = resolve_answer(KIND, dont_know, 1)
    assert (qa.answer, qa.used_default) == ("Software", True)


def test_answer_notes_say_what_free_text_led_to():
    request = HiringRequest(role="Software Engineer", location="Texas", country_code="us", currency="USD")
    log = [
        resolve_answer(KIND, "backend mostly", 2),  # free text: noted with what it led to
        resolve_answer(
            Question(id="q2", topic="location", text="Where?"), "", 2
        ),  # no answer: nothing to say
        resolve_answer(KIND, "Civil", 2),  # an offered option: the Q&A log already shows it
        resolve_answer(KIND, "not sure", 2),  # the default: shown as such in the Q&A log
        resolve_answer(KIND, "old round", 1),  # only the last round led to the search
    ]
    assert answer_notes(log, request) == [
        "Answer 'backend mostly' to 'Which kind?': searched for Software Engineer in Texas"
    ]


def test_resume_schema_accepts_known_ids_only():
    schema = answers_schema([KIND, Question(id="q2", topic="location", text="Where?")])
    assert schema.model_validate({"answers": {"q1": "Civil"}}).answers.q2 == ""  # missing = default
    with pytest.raises(pydantic.ValidationError):
        schema.model_validate({"answers": {"1": "Civil"}})  # a UI keying by position is rejected


# --- Remembered preferences (D93) -------------------------------------------------------------
def test_remembered_preferences_fill_only_what_the_request_leaves_open():
    from scout.models import Preferences

    remembered = Preferences(currency="USD", work_mode="remote", country="in")
    request, _ = build_request(parsed(), RequestOverrides(), remembered)
    assert (request.currency, request.work_mode) == ("USD", "remote")
    stated, _ = build_request(parsed(work_mode="onsite"), RequestOverrides(currency="GBP"), remembered)
    assert (stated.currency, stated.work_mode) == ("GBP", "onsite")  # what the user says wins

    notes = default_assumptions(request, RequestOverrides(), parsed(), remembered, "Data Analyst, Bangalore")
    assert "Work mode: remote, remembered from your earlier runs" in notes
    assert (
        "Currency: USD, remembered from your earlier runs; salaries stay in INR as the employers wrote "
        "them, the band also in USD"
    ) in notes
    assert (
        "Country: India, your usual market (remembered), offered as the default because the request "
        "names no country"
    ) in notes
    named = default_assumptions(request, RequestOverrides(), parsed(), remembered, "Data Analyst, India")
    assert not any(n.startswith("Country:") for n in named)  # the recruiter named it: nothing to disclose
    plain = default_assumptions(
        *build_request(parsed(), RequestOverrides())[:1], RequestOverrides(), parsed()
    )
    assert "Work mode: any (not specified)" in plain and not any("remembered" in n for n in plain)


def test_the_usual_country_reaches_the_intake_prompt_only_when_remembered():
    with_usual = assess_messages("Engineer, Cambridge", [], final=False, usual_country="United States")[
        1
    ].content
    assert "This recruiter usually hires in United States (remembered from earlier runs)." in with_usual
    without = assess_messages("Engineer, Cambridge", [], final=False)[1].content
    assert "usually hires" not in without  # every other prompt, and its cached answer, is unchanged
