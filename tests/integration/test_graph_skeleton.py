"""The walking skeleton: the real graph, real routing and the SQLite checkpointer."""

from __future__ import annotations

import logging
import typing

import pytest
from pydantic import BaseModel, SecretStr

from scout import graph as graph_module
from scout.graph import NODES, build_graph, mermaid, open_checkpointer
from scout.models import STATE_MODELS, Brief, Funnel, JobQuery, Posting, RunPolicy
from scout.state import ScoutContext, ScoutState, initial_state
from tests.fakes import FakeSource, clear_bundle


def _start(settings):
    return initial_state("Data Analyst, Bangalore", settings.run_policy(), auto_approve_plan=True)


def _run(settings, thread_id: str = "t1") -> list[str]:
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    visited: list[str] = []
    for part in graph.stream(
        _start(settings),
        {"configurable": {"thread_id": thread_id}},
        context=ScoutContext(settings=settings, llms=clear_bundle(), job_source=FakeSource()),
        stream_mode="updates",
        version="v2",
        durability="sync",
    ):
        visited.extend(part["data"].keys())
    return visited


def test_skeleton_runs_end_to_end_with_a_bounded_broaden_loop(settings):
    visited = _run(settings)
    assert visited[0] == "assess_request"
    assert visited[-2:] == ["render_brief", "remember_preferences"]  # the Store learns last (D93)
    # The stub finds nothing, so the real router broadens exactly the allowed number of times.
    assert visited.count("broaden_search") == settings.max_broaden_attempts
    assert visited.count("fetch_postings") == 1 + settings.max_broaden_attempts


def test_finished_state_survives_a_process_restart_without_serializer_warnings(settings, caplog):
    caplog.set_level(logging.WARNING)
    _run(settings, "restart-me")
    # A brand-new connection and graph, as after restarting the process.
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    snapshot = graph.get_state({"configurable": {"thread_id": "restart-me"}})
    assert not snapshot.next and not snapshot.tasks  # finished
    assert snapshot.values["brief_source"] == "template"  # nothing found: no LLM call for the words
    assert isinstance(snapshot.values["brief"], Brief)
    assert isinstance(snapshot.values["policy"], RunPolicy)
    # Warnings here would mean a state model is missing from the allow-list.
    assert not [r for r in caplog.records if "unregistered" in r.getMessage() or "Blocked" in r.getMessage()]


def _our_models_in(hint: typing.Any, found: set[type]) -> set[type]:
    """Our Pydantic models reachable from a type hint, including models nested in their fields.
    LangChain's message classes are skipped: they are on LangGraph's built-in safe list."""
    if isinstance(hint, type) and issubclass(hint, BaseModel):
        if not hint.__module__.startswith("scout") or hint in found:
            return found
        found.add(hint)
        for field in hint.model_fields.values():
            _our_models_in(field.annotation, found)
    for arg in typing.get_args(hint):
        _our_models_in(arg, found)
    return found


def test_every_model_kept_in_state_is_on_the_serializer_allow_list():
    found: set[type] = set()
    for hint in typing.get_type_hints(ScoutState, include_extras=True).values():
        _our_models_in(hint, found)
    assert JobQuery in found  # the walk reaches nested models
    assert found <= set(STATE_MODELS), f"add to STATE_MODELS: {found - set(STATE_MODELS)}"


def test_checkpoints_never_contain_secrets(settings):
    secret = "fake-gemini-key-0123456789"
    with_secret = settings.model_copy(update={"gemini_api_key": SecretStr(secret)})
    _run(with_secret, "secrets")
    assert secret.encode() not in settings.checkpoint_db.read_bytes()  # context is not checkpointed


def test_unknown_thread_has_no_checkpoint(settings):
    graph = build_graph(open_checkpointer(settings.checkpoint_db))
    assert graph.get_state({"configurable": {"thread_id": "nope"}}).created_at is None


def test_mermaid_shows_every_node():
    text = mermaid()
    for name in NODES:
        assert name in text


def test_send_fan_out_survives_a_crash_and_only_reruns_the_failed_batch(settings, monkeypatch):
    postings = [Posting(id=f"{i:03d}", title="Data Analyst") for i in range(45)]  # 3 batches of 20
    calls: list[int] = []
    aggregates: list[int] = []

    def collect(state):
        return {"postings": postings, "funnel": Funnel(fetched=45, unique=45, relevant_prescreen=45)}

    def flaky_batch(payload):
        calls.append(payload["batch_id"])
        if payload["batch_id"] == 1 and calls.count(1) == 1:
            raise RuntimeError("batch 1 crashed")
        return {"analysed_batches": [payload["batch_id"]]}

    def aggregate(state):
        aggregates.append(1)
        return {}

    monkeypatch.setitem(graph_module.NODES, "collect_postings", collect)
    monkeypatch.setitem(graph_module.NODES, "analyse_batch", flaky_batch)
    monkeypatch.setitem(graph_module.NODES, "aggregate_market", aggregate)
    config = {"configurable": {"thread_id": "fan-out"}}
    context = ScoutContext(settings=settings, llms=clear_bundle(), job_source=FakeSource())

    with pytest.raises(RuntimeError, match="batch 1 crashed"):
        build_graph(open_checkpointer(settings.checkpoint_db)).invoke(
            _start(settings), config, context=context, version="v2", durability="sync"
        )

    restarted = build_graph(open_checkpointer(settings.checkpoint_db))
    assert "analyse_batch" in restarted.get_state(config).next
    out = restarted.invoke(None, config, context=context, version="v2", durability="sync")

    assert sorted(out.value["analysed_batches"]) == [0, 1, 2]
    assert calls.count(0) == 1 and calls.count(2) == 1 and calls.count(1) == 2  # only batch 1 re-ran
    assert aggregates == [1]  # aggregate runs once, after every batch
