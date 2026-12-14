"""Long-term memory through the real graph: a LangGraph Store remembers the user across runs (D93)."""

from __future__ import annotations

from langgraph.types import Command

from scout.graph import build_graph, open_checkpointer
from scout.memory import forget, open_store, recall
from scout.models import Posting, Preferences, RequestOverrides
from scout.state import ScoutContext, initial_state
from tests.fakes import FakeSource, assessment, fake_bundle, fake_model, question, reading_model


def ads(n: int = 35) -> list[Posting]:
    """Bangalore Data Analyst ads; every fifth discloses an annual salary, so there is a band."""
    return [
        Posting(
            id=f"p{i:03d}",
            title="Data Analyst",
            company=f"Co {i}",
            area=["India", "Karnataka", "Bangalore"],
            salary_min=1_000_000 + 10_000 * i if i % 5 == 0 else None,
            salary_max=1_400_000 + 10_000 * i if i % 5 == 0 else None,
            salary_is_predicted=i % 5 != 0,
        )
        for i in range(n)
    ]


def start(graph, settings, thread, intake, overrides=None, request="Data Analyst, Bangalore"):
    bundle = fake_bundle(intake, None, reading_model())
    state = initial_state(request, settings.run_policy(), overrides, auto_approve_plan=True)
    context = ScoutContext(settings=settings, llms=bundle, job_source=FakeSource(ads()))
    config = {"configurable": {"thread_id": thread}}
    return graph.invoke(state, config, context=context, version="v2", durability="sync"), config, context


def test_a_finished_run_teaches_the_store_and_the_next_run_uses_it_and_says_so(settings):
    store = open_store(settings.preferences_db)
    graph = build_graph(open_checkpointer(settings.checkpoint_db), store)

    first, _, _ = start(
        graph, settings, "one", fake_model(assessment()), RequestOverrides(currency="USD", work_mode="remote")
    )
    assert first.value["learned"] == ["country India", "currency USD", "work_mode remote"]
    assert first.value["brief"].recommendations.salary_band_converted.currency == "USD"

    intake = fake_model(assessment())
    second, _, _ = start(graph, settings, "two", intake)  # nothing stated this time
    request = second.value["request"]
    assert (request.currency, request.work_mode) == ("USD", "remote")
    notes = second.value["brief"].run_notes.assumptions
    assert "Work mode: remote, remembered from your earlier runs" in notes
    assert any(n.startswith("Currency: USD, remembered from your earlier runs") for n in notes)
    assert any(n.startswith("Country: India, your usual market (remembered)") for n in notes)
    assert "usually hires in India" in intake.prompts[0][-1].content  # the hint reached the LLM
    assert second.value["learned"] == []  # nothing new was stated

    third, _, _ = start(graph, settings, "three", fake_model(assessment()), RequestOverrides(currency="GBP"))
    assert third.value["request"].currency == "GBP"  # what the user says wins over what is remembered
    assert third.value["learned"] == ["currency GBP"]
    assert recall(store).currency == "GBP"


def test_a_resumed_run_keeps_the_preferences_it_started_with(settings):
    store = open_store(settings.preferences_db)
    graph = build_graph(open_checkpointer(settings.checkpoint_db), store)
    start(graph, settings, "teach", fake_model(assessment()), RequestOverrides(currency="USD"))

    asks = assessment(
        role="Analyst",
        questions=[question("role", "Which analyst?", ["Data Analyst", "Business Analyst"], "Data Analyst")],
    )
    paused, config, context = start(
        graph, settings, "paused", fake_model(asks, assessment()), request="Analyst, Bangalore"
    )
    assert paused.interrupts and paused.value["remembered"] == Preferences(currency="USD", country="in")
    forget(store)  # the Store changes while the run waits at its question
    pending = paused.interrupts[0]
    done = graph.invoke(
        Command(resume={pending.id: {"answers": {"q1": "1"}}}),
        config,
        context=context,
        version="v2",
        durability="sync",
    )
    assert done.value["request"].currency == "USD"  # read once, kept in the checkpoint: same choices


def test_without_a_store_the_graph_runs_and_remembers_nothing(settings):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))  # e.g. `scout graph`, older callers
    result, _, _ = start(graph, settings, "solo", fake_model(assessment()), RequestOverrides(currency="USD"))
    assert result.value["learned"] == [] and result.value["request"].currency == "USD"
