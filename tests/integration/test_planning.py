"""Phase 6: search planning and the plan-review pause, through the real graph."""

from __future__ import annotations

import pydantic
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.errors import LLMUnavailableError
from scout.graph import build_graph, open_checkpointer
from scout.models import SearchPlan
from scout.state import ScoutContext, initial_state
from tests.fakes import FakeSource, assessment, failing_model, fake_bundle, fake_model, plan_reply, postings


class Run:
    def __init__(self, settings):
        self.settings = settings
        self.graph = build_graph(open_checkpointer(settings.checkpoint_db))
        # Shared across invokes, so tests can see what was searched; 40 postings: no broadening.
        self.source = FakeSource(postings(40))

    def start(self, thread, planner, *, review=True, request="Data Analyst, Bangalore"):
        state = initial_state(request, self.settings.run_policy(), auto_approve_plan=not review)
        return self.invoke(state, thread, planner)

    def invoke(self, payload, thread, planner, intake=None):
        bundle = fake_bundle(intake or fake_model(assessment()), planner)
        return self.graph.invoke(
            payload,
            {"configurable": {"thread_id": thread}},
            context=ScoutContext(settings=self.settings, llms=bundle, job_source=self.source),
            version="v2",
            durability="sync",
        )

    def review(self, thread, edits, planner=None):
        pending = self.state(thread).interrupts[0]
        return self.invoke(Command(resume={pending.id: edits}), thread, planner or fake_model())

    def state(self, thread):
        return self.graph.get_state({"configurable": {"thread_id": thread}})


@pytest.fixture
def run(settings):
    return Run(settings)


def test_the_planners_tool_call_becomes_the_validated_plan(run):
    raw = ("Business Data Analyst", "Senior Reporting Analyst", "Reporting Analyst", "Data Analyst")
    out = run.start("p", fake_model(plan_reply(raw, "Mumbai")), review=False)
    plan: SearchPlan = out.value["search_plan"]
    assert plan.titles() == ["Data Analyst", "Reporting Analyst"]  # role first; repeat and level dropped
    assert (plan.where, plan.scope, plan.max_days_old, plan.target_postings) == ("Bangalore", "city", 30, 150)
    notes = " ".join(out.value["assumptions"])
    assert "already covered by 'Data Analyst'" in notes and "another seniority level" in notes
    assert "planner suggested 'Mumbai'" in notes
    # What the ToolNode will execute (Phase 7): the validated titles and place, nothing else.
    [message] = [m for m in out.value["messages"] if isinstance(m, AIMessage)]
    assert (
        message.tool_calls[0]["args"]
        == plan.call()
        == {"queries": plan.model_dump()["queries"], "where": "Bangalore"}
    )


def test_the_planner_model_is_bound_to_the_search_tool(run):
    planner = fake_model(plan_reply())
    run.start("bound", planner, review=False)
    assert planner.bound_tools == ["search_jobs"] and planner.tool_choice == "any"


def test_a_malformed_tool_call_gets_one_repair_round(run):
    broken = AIMessage(
        content="", tool_calls=[{"name": "search_jobs", "args": {"where": "Bangalore"}, "id": "x"}]
    )
    planner = fake_model(broken, plan_reply(("Data Analyst", "Reporting Analyst")))
    out = run.start("repair", planner, review=False)
    assert out.value["search_plan"].titles() == ["Data Analyst", "Reporting Analyst"]  # not the fallback
    assert "tool call was not valid" in planner.prompts[1][-1].content  # the model was told what was wrong


def test_the_planner_sees_the_validated_request_and_the_policy(run):
    planner = fake_model(plan_reply())
    run.start("prompt", planner, review=False)
    system, human = planner.prompts[0]
    assert "search_jobs" in system.content and "role: Data Analyst" in human.content


def test_no_usable_plan_falls_back_to_the_role_title(run):
    planner = fake_model(AIMessage(content="I'd search LinkedIn."), AIMessage(content="Still no tool call."))
    out = run.start("fallback", planner, review=False)
    assert out.value["search_plan"].titles() == ["Data Analyst"]
    assert any("no usable search plan" in n for n in out.value["assumptions"])


def test_planner_outage_keeps_the_run_resumable(run):
    with pytest.raises(LLMUnavailableError):
        run.start("down", failing_model(), review=False)
    assert run.state("down").next == ("plan_search",)  # intake is kept; only planning re-runs
    out = run.invoke(None, "down", fake_model(plan_reply()))
    assert out.value["search_plan"].titles() == ["Data Analyst"]


def test_review_pauses_with_the_plan_and_enter_approves_it(run):
    out = run.start("review", fake_model(plan_reply(("Data Analyst", "BI Analyst"))))
    pending = out.interrupts[0].value
    assert (pending["kind"], pending["max_titles"], pending["plan"]["target_postings"]) == (
        "plan_review",
        3,
        150,
    )
    assert [q["title"] for q in pending["plan"]["queries"]] == ["Data Analyst", "BI Analyst"]
    assert run.state("review").next == ("review_plan",)
    out = run.review("review", {})  # approved as is
    assert out.interrupts == ()
    assert out.value["search_plan"].titles() == ["Data Analyst", "BI Analyst"]
    assert "Search plan reviewed and approved by the user" in out.value["assumptions"]


def test_review_edits_replace_the_tool_call_instead_of_adding_one(run):
    run.start("edit", fake_model(plan_reply(("Data Analyst", "BI Analyst"))))
    out = run.review("edit", {"titles": ["Data Analyst", "Reporting Analyst"], "max_days_old": 60})
    plan = out.value["search_plan"]
    assert (plan.titles(), plan.max_days_old) == (["Data Analyst", "Reporting Analyst"], 60)
    tool_calls = [m for m in out.value["messages"] if isinstance(m, AIMessage)]
    assert len(tool_calls) == 1  # replaced by id, so the ToolNode runs only the edited plan
    assert tool_calls[0].tool_calls[0]["args"] == plan.call()  # the window is read from search_plan


def test_reviewed_edits_are_what_the_job_source_is_asked(run):
    run.start("edited-search", fake_model(plan_reply(("Data Analyst", "BI Analyst"))))
    assert run.source.calls == []  # nothing is searched before the review
    edits = {"titles": ["Data Analyst"], "where": "Karnataka", "scope": "region", "max_days_old": 60}
    run.review("edited-search", edits)
    [query] = run.source.calls  # no postings: one page of the one title
    assert (query.title, query.where, query.scope, query.max_days_old, query.country) == (
        "Data Analyst",
        "Karnataka",
        "region",
        60,
        "in",
    )
    assert query.run_id == "edited-search"  # the run's own budget and replay


def test_an_invalid_edit_is_rejected_and_the_review_stays_pending(run):
    run.start("bad", fake_model(plan_reply()))
    with pytest.raises(pydantic.ValidationError):
        run.review("bad", {"max_days_old": 45})
    assert run.state("bad").interrupts


def test_review_survives_a_restart(settings):
    Run(settings).start("restart", fake_model(plan_reply(("Data Analyst", "BI Analyst"))))
    second = Run(settings)  # new process: the plan is read back from the checkpoint
    pending = second.state("restart").interrupts[0]
    assert [q["title"] for q in pending.value["plan"]["queries"]] == ["Data Analyst", "BI Analyst"]
    planner = fake_model()  # must not be called again
    out = second.review("restart", {}, planner)
    assert out.interrupts == () and planner.prompts == []


def test_yes_skips_the_review(run):
    out = run.start("yes", fake_model(plan_reply()), review=False)
    assert out.interrupts == ()
    assert "Search plan reviewed and approved by the user" not in out.value["assumptions"]
