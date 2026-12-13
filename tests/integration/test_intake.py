"""Phase 5: intake and the human-in-the-loop pause, through the real graph and SQLite checkpointer.

Tests A-D are the acceptance tests from the build plan:
  A  clear request         -> no pause
  B  ambiguous request     -> the graph genuinely pauses with 1-3 questions
  C  answers               -> the SAME thread resumes (also across a process restart)
  D  vague answer          -> a bounded follow-up, then defaults, recorded as assumptions
"""

from __future__ import annotations

import pydantic
import pytest
from langgraph.types import Command

from scout.config import Settings
from scout.errors import LLMUnavailableError
from scout.graph import build_graph, open_checkpointer
from scout.models import HiringRequest, RequestOverrides
from scout.state import ScoutContext, initial_state
from tests.fakes import FakeSource, assessment, failing_model, fake_bundle, fake_model, question, tool_reply

ENGINEER_QUESTIONS = [
    question("role", "Which kind of engineer?", ["Software", "Civil", "Mechanical"], "Software"),
    question("location", "Where in Texas?", ["Statewide", "Austin", "Dallas"], "Statewide"),
]


def engineer_texas(questions=ENGINEER_QUESTIONS):
    return assessment("Engineer", "Texas", "us", scope="region", questions=questions)


class Run:
    """One graph + one settings object; mirrors what the CLI does, without the UI."""

    def __init__(self, settings):
        self.settings = settings
        self.graph = build_graph(open_checkpointer(settings.checkpoint_db))

    def start(self, thread, llm, request="Data Analyst, Bangalore", overrides=None):
        # These tests are about intake, so the plan-review pause is skipped (as with --yes).
        state = initial_state(request, self.settings.run_policy(), overrides, auto_approve_plan=True)
        return self._invoke(state, thread, llm)

    def answer(self, thread, answers_by_id, llm):
        pending = self.state(thread).interrupts[0]
        return self._invoke(Command(resume={pending.id: {"answers": answers_by_id}}), thread, llm)

    def state(self, thread):
        return self.graph.get_state({"configurable": {"thread_id": thread}})

    def _invoke(self, payload, thread, llm):
        return self.graph.invoke(
            payload,
            {"configurable": {"thread_id": thread}},
            context=ScoutContext(settings=self.settings, llms=fake_bundle(llm), job_source=FakeSource()),
            version="v2",
            durability="sync",
        )


@pytest.fixture
def run(settings):
    return Run(settings)


# --- Test A: clear request -> no pause ----------------------------------------------------
def test_a_clear_request_skips_the_pause(run):
    llm = fake_model(assessment(assumptions=["Bangalore means Bengaluru, India"]))
    out = run.start("a", llm)
    assert out.interrupts == ()
    request = out.value["request"]
    assert isinstance(request, HiringRequest)
    assert (request.role, request.country_code, request.currency) == ("Data Analyst", "in", "INR")
    assert "Currency: INR, the local currency of India" in out.value["assumptions"]
    assert "Bangalore means Bengaluru, India" in out.value["assumptions"]
    assert len(llm.prompts) == 1  # one intake call, no questions


# --- Test B: ambiguous request -> genuine pause ---------------------------------------------
def test_b_ambiguous_request_pauses_with_targeted_questions(run):
    out = run.start("b", fake_model(engineer_texas()), "Engineer, Texas")
    assert len(out.interrupts) == 1
    payload = out.interrupts[0].value
    assert payload["round"] == 1
    assert [q["id"] for q in payload["questions"]] == ["q1", "q2"]
    assert payload["questions"][0]["default"] == "Software"
    snapshot = run.state("b")
    assert snapshot.next == ("ask_user",)  # paused inside the graph, not in a normal function call
    assert "request" not in snapshot.values


# --- Test C: answers -> the same thread resumes ---------------------------------------------
def test_c_answers_resume_the_same_thread(run):
    llm = fake_model(engineer_texas(), assessment("Backend Software Engineer", "Austin", "us"))
    run.start("c", llm, "Engineer, Texas")
    out = run.answer("c", {"q1": "Software, mostly backend", "q2": "Austin"}, llm)
    assert out.interrupts == ()
    assert out.value["request"].role == "Backend Software Engineer"
    assert [qa.answer for qa in out.value["qa_log"]] == ["Software, mostly backend", "Austin"]
    assert out.value["clarification_rounds"] == 1
    # The second intake prompt contains the answers; the pause itself made no LLM call.
    assert len(llm.prompts) == 2
    assert "A: <answer>Austin</answer>" in llm.prompts[1][-1].content


def test_c_resume_works_after_a_process_restart(settings):
    Run(settings).start("restart", fake_model(engineer_texas()), "Engineer, Texas")
    # New connection, new graph, new LLM: as if the CLI was closed and `scout resume` started.
    second = Run(settings)
    pending = second.state("restart").interrupts[0]
    assert pending.value["questions"][1]["text"] == "Where in Texas?"  # read from the checkpoint
    llm = fake_model(assessment("Software Engineer", "Dallas", "us"))
    out = second.answer("restart", {"q1": "", "q2": "Dallas"}, llm)
    assert out.value["request"].location == "Dallas"
    assert out.value["qa_log"][0].used_default is True  # empty answer -> the default "Software"
    assert len(llm.prompts) == 1  # only the re-assessment; questions were never regenerated


# --- Test D: vague answer -> bounded follow-up, then defaults ------------------------------
def test_d_vague_answer_gets_one_follow_up_then_defaults(run):
    follow_up = [question("role", "Search all disciplines or Software?", ["All", "Software"], "Software")]
    llm = fake_model(
        engineer_texas(),
        engineer_texas(follow_up),  # the first answer was vague
        assessment(
            "Software Engineer", "Texas", "us", scope="region", assumptions=["Used the default: Software"]
        ),
    )
    run.start("d", llm, "Engineer, Texas")
    out = run.answer("d", {"q1": "both", "q2": "statewide"}, llm)  # "both" is for the model to judge
    assert out.interrupts[0].value["round"] == 2  # one follow-up round
    out = run.answer("d", {"q1": ""}, llm)  # still no clear answer: Enter = default
    assert out.interrupts == ()
    assert out.value["clarification_rounds"] == 2  # never more than the policy allows
    assert out.value["request"].role == "Software Engineer"
    assert "Used the default: Software" in out.value["assumptions"]
    assert "final round" in llm.prompts[2][-1].content  # the last call was told not to ask again


def test_d_final_round_sees_what_was_offered_and_records_what_it_did(run):
    follow_up = [
        question("role", "Search all disciplines or Software?", ["All engineering", "Software"], "Software")
    ]
    llm = fake_model(engineer_texas(), engineer_texas(follow_up), engineer_texas([]))
    run.start("vague", llm, "Engineer, Texas")
    out = run.answer("vague", {"q1": "both", "q2": "whatever"}, llm)
    assert out.interrupts[0].value["final"] is True  # the UI can warn: last round
    out = run.answer("vague", {"q1": "hmm, not sure"}, llm)
    final_prompt = llm.prompts[-1][-1].content
    assert "default: Statewide" in final_prompt and "default: Software" in final_prompt
    assert any("'hmm, not sure'" in a for a in out.value["assumptions"])  # Python says what happened


def test_questions_left_on_the_final_round_become_visible_assumptions(run):
    llm = fake_model(engineer_texas(), engineer_texas(), engineer_texas(ENGINEER_QUESTIONS[:1]))
    run.start("final", llm, "Engineer, Texas")
    run.answer("final", {"q1": "x", "q2": "y"}, llm)
    out = run.answer("final", {"q1": "z", "q2": "w"}, llm)
    assert out.interrupts == ()
    assert any(a.startswith("Proceeded without clarifying") for a in out.value["assumptions"])


# --- Edge cases ---------------------------------------------------------------------------------
def test_unsupported_market_is_asked_then_stops_with_a_clear_reason(run):
    ireland = assessment("Nurse", "Dublin", "ie")
    llm = fake_model(ireland, ireland, ireland)
    out = run.start("ie", llm, "Nurse, Dublin")
    assert "does not cover" in out.interrupts[0].value["questions"][0]["text"]  # templated, not LLM
    run.answer("ie", {"q1": "Dublin please"}, llm)
    out = run.answer("ie", {"q1": "still Dublin"}, llm)
    assert out.interrupts == ()
    assert "not one of the 19 markets" in out.value["abort_reason"]
    assert "request" not in out.value  # stopped before planning: no search, no fake brief


def test_missing_location_is_asked_without_relying_on_the_llm(run):
    out = run.start("noloc", fake_model(assessment("Data Scientist", None, None)), "Data Scientist")
    assert out.interrupts[0].value["questions"][0]["topic"] == "location"


def test_llm_outage_keeps_the_run_resumable(run):
    with pytest.raises(LLMUnavailableError):
        run.start("down", failing_model())
    assert run.state("down").next == ("assess_request",)  # stopped before intake, not finished
    out = run._invoke(None, "down", fake_model(assessment()))  # provider is back: `scout resume`
    assert out.value["request"].role == "Data Analyst"


def test_outage_after_answers_keeps_the_answers(run):
    run.start("o", fake_model(engineer_texas()), "Engineer, Texas")
    with pytest.raises(LLMUnavailableError):
        run.answer("o", {"q1": "Civil", "q2": "Austin"}, failing_model())
    assert run.state("o").next == ("assess_request",)
    out = run._invoke(None, "o", fake_model(assessment("Civil Engineer", "Austin", "us")))
    assert out.value["request"].role == "Civil Engineer"
    assert [qa.answer for qa in out.value["qa_log"]] == ["Civil", "Austin"]  # nothing to retype


def test_unusable_model_output_stops_with_a_clear_reason(run):
    garbage = tool_reply("RequestAssessment", {"parsed": "nonsense"})
    out = run.start("garbage", fake_model(garbage, garbage))  # first answer and the repair round
    assert "did not fit the expected format" in out.value["abort_reason"]


def test_answers_with_unknown_ids_are_rejected_and_can_be_retried(run):
    llm = fake_model(engineer_texas(), assessment("Civil Engineer", "Austin", "us"))
    run.start("ids", llm, "Engineer, Texas")
    pending = run.state("ids").interrupts[0]
    with pytest.raises(pydantic.ValidationError):  # keyed by position, as a careless UI might do
        run._invoke(Command(resume={pending.id: {"answers": {"1": "Civil"}}}), "ids", llm)
    assert run.state("ids").interrupts  # still waiting, nothing was stored
    out = run.answer("ids", {"q1": "Civil", "q2": "Austin"}, llm)
    assert out.value["request"].role == "Civil Engineer"


def test_pause_payload_says_what_kind_of_pause_it_is(run):
    out = run.start("kind", fake_model(engineer_texas()), "Engineer, Texas")
    assert out.interrupts[0].value["kind"] == "clarification"
    assert out.interrupts[0].value["final"] is False  # round 1 of 2


@pytest.mark.parametrize(("rounds", "pauses"), [(0, 0), (1, 1), (3, 3)])
def test_the_round_policy_is_honoured(tmp_path, rounds, pauses):
    settings = Settings(_env_file=None, cache_dir=tmp_path, max_clarification_rounds=rounds)
    run = Run(settings)
    llm = fake_model(*[engineer_texas()] * (rounds + 1))  # the model keeps asking every round
    out = run.start("p", llm, "Engineer, Texas")
    seen = 0
    while out.interrupts:
        seen += 1
        out = run.answer("p", {"q1": "", "q2": ""}, llm)
    assert seen == pauses
    assert out.value["request"].role == "Engineer"  # proceeds with what it has, and says so
    assert "final round" in llm.prompts[-1][-1].content
    assert all("final round" not in p[-1].content for p in llm.prompts[:-1])


def test_cli_flags_win_over_what_the_llm_parsed(run):
    out = run.start(
        "flags",
        fake_model(assessment(seniority="mid")),
        overrides=RequestOverrides(seniority="senior", currency="USD"),
    )
    assert (out.value["request"].seniority, out.value["request"].currency) == ("senior", "USD")


def test_an_invalid_resume_value_is_rejected_and_the_question_stays_pending(run):
    llm = fake_model(engineer_texas())
    run.start("bad", llm, "Engineer, Texas")
    pending = run.state("bad").interrupts[0]
    with pytest.raises(pydantic.ValidationError):
        run._invoke(Command(resume={pending.id: {"answers": "not a mapping"}}), "bad", llm)
    assert run.state("bad").interrupts  # still waiting for a valid answer
