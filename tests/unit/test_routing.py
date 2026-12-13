"""Every conditional edge, tested as a plain function of state."""

from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Send

from scout.models import Funnel, HiringRequest, JobQuery, Posting, RunPolicy, SearchPlan
from scout.routing import (
    make_batches,
    route_after_assess,
    route_after_collect,
    route_after_frame,
    route_after_plan,
    route_after_validate,
    should_broaden,
)

POLICY = RunPolicy(min_relevant_postings=30, max_broaden_attempts=2, batch_size=20, max_brief_attempts=2)


def _postings(n: int) -> list[Posting]:
    return [Posting(id=f"{i:03d}", title="Data Analyst") for i in reversed(range(n))]


REQUEST = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")


def _plan(scope="city", days=30) -> SearchPlan:
    return SearchPlan(
        queries=[JobQuery(title="Data Analyst", match="title")],
        where="Bangalore" if scope != "country" else "India",
        scope=scope,
        max_days_old=days,
        target_postings=150,
    )


# --- Decision 1: clarify or skip -------------------------------------------------------
def test_clear_request_skips_the_pause():
    assert route_after_assess({"needs_clarification": False, "request": REQUEST}) == "plan_search"


def test_unclear_request_pauses_to_ask():
    assert route_after_assess({"needs_clarification": True}) == "ask_user"


def test_clarification_is_bounded_by_the_policy():
    policy = RunPolicy(max_clarification_rounds=2)
    state = {"policy": policy, "needs_clarification": True, "request": REQUEST}
    assert route_after_assess({**state, "clarification_rounds": 1}) == "ask_user"
    assert route_after_assess({**state, "clarification_rounds": 2}) == "plan_search"  # out of rounds


def test_never_searches_without_a_validated_request():
    assert route_after_assess({"needs_clarification": False}) == END
    out_of_rounds = {"policy": RunPolicy(max_clarification_rounds=1), "needs_clarification": True}
    assert route_after_assess({**out_of_rounds, "clarification_rounds": 1}) == END


def test_unsupported_request_stops_even_if_unclear():
    assert route_after_assess({"needs_clarification": True, "abort_reason": "Ireland not covered"}) == END


def test_plan_review_is_skipped_only_with_yes():
    assert route_after_plan({"auto_approve_plan": True}) == "fetch_postings"
    assert route_after_plan({}) == "review_plan"


# --- Decision 2: enough postings or broaden -------------------------------------------
def test_too_few_postings_with_retries_left_broadens():
    state = {
        "policy": POLICY,
        "funnel": Funnel(relevant_prescreen=12),
        "broaden_count": 1,
        "search_plan": _plan(),
    }
    assert should_broaden(state) is True
    assert route_after_collect(state) == "broaden_search"


def test_29_broadens_and_30_does_not():
    base = {"policy": POLICY, "broaden_count": 0, "search_plan": _plan()}
    assert should_broaden({**base, "funnel": Funnel(relevant_prescreen=29)}) is True
    assert should_broaden({**base, "funnel": Funnel(relevant_prescreen=30)}) is False


def test_nothing_left_to_widen_never_broadens():
    state = {"policy": POLICY, "funnel": Funnel(relevant_prescreen=0), "broaden_count": 0}
    assert should_broaden({**state, "search_plan": _plan("country", 60)}) is False  # widest already
    assert should_broaden({**state, "search_plan": _plan("country", 30)}) is True  # the window is left
    assert should_broaden(state) is False  # no plan at all


def test_reposts_are_never_analysed():
    postings = [Posting(id="a", title="Data Analyst"), Posting(id="b", title="Data Analyst", repost_of="a")]
    state = {
        "policy": POLICY,
        "funnel": Funnel(relevant_prescreen=40),
        "broaden_count": 0,
        "postings": postings,
        "request": REQUEST,
    }
    [send] = route_after_collect(state)
    assert [p["id"] for p in send.arg["postings"]] == ["a"]


def test_retry_limit_reached_continues_with_what_we_have():
    state = {"policy": POLICY, "funnel": Funnel(relevant_prescreen=12), "broaden_count": 2}
    assert should_broaden(state) is False


def test_enough_postings_do_not_broaden():
    state = {"policy": POLICY, "funnel": Funnel(relevant_prescreen=30), "broaden_count": 0}
    assert should_broaden(state) is False


def test_api_failure_never_broadens():
    state = {"policy": POLICY, "funnel": Funnel(relevant_prescreen=0), "broaden_count": 0, "api_fatal": True}
    assert should_broaden(state) is False


def test_no_postings_skip_straight_to_aggregate():
    state = {"policy": POLICY, "funnel": Funnel(), "broaden_count": 2, "postings": []}
    assert route_after_collect(state) == "aggregate_market"


def test_enough_postings_fan_out_one_send_per_batch_in_stable_order():
    state = {
        "policy": POLICY,
        "funnel": Funnel(relevant_prescreen=45),
        "postings": _postings(45),
        "request": REQUEST,
    }
    sends = route_after_collect(state)
    assert [type(s) for s in sends] == [Send, Send, Send]
    assert all(s.arg["request"] == REQUEST.model_dump(mode="json") for s in sends)  # plain JSON payload
    assert [s.arg["batch_id"] for s in sends] == [0, 1, 2]
    assert [len(s.arg["postings"]) for s in sends] == [20, 20, 5]
    first_ids = [p["id"] for p in sends[0].arg["postings"]]
    assert first_ids == sorted(first_ids)  # sorted by id, so batches are reproducible


def test_batches_accept_dicts_after_a_checkpoint_reload():
    as_dicts = [p.model_dump(mode="json") for p in _postings(3)]
    assert make_batches(as_dicts, 2) == make_batches(_postings(3), 2)


# --- Brief validation loop -------------------------------------------------------------
def test_valid_brief_is_rendered():
    assert route_after_validate({"policy": POLICY, "brief_valid": True}) == "render_brief"


def test_invalid_brief_gets_one_repair_round_then_renders():
    draft = {"summary": "s", "insights": [], "job_title": "t", "outlook_reason": "r"}
    state = {"policy": POLICY, "brief_valid": False, "brief_draft": draft}
    assert route_after_validate({**state, "brief_attempts": 1}) == "write_brief"
    assert route_after_validate({**state, "brief_attempts": 2}) == "render_brief"


def test_no_draft_at_all_renders_the_template_without_asking_again():
    state = {"policy": POLICY, "brief_valid": False, "brief_draft": None, "brief_attempts": 1}
    assert route_after_validate(state) == "render_brief"


def test_the_llm_writes_only_when_there_is_evidence():
    def frame(status):
        outlook = {
            "label": "Favourable",
            "confidence": "low",
            "postings": 0,
            "values": {},
            "steps": [],
            "reason": "r.",
        }
        return {
            "brief_frame": {
                "evidence_status": status, "banner": None, "facts": [], "outlook": outlook, "general": {},
                "title_options": ["Data Analyst"], "lead_skills": [], "skills_note": "", "summary": "s.",
            }
        }  # fmt: skip

    assert route_after_frame(frame("none")) == "render_brief"
    assert route_after_frame(frame("thin")) == "write_brief"
    assert route_after_frame(frame("sufficient")) == "write_brief"
