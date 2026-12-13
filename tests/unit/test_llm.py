"""The model chain: fallbacks, one repair round, and error classification."""

from __future__ import annotations

import groq
import httpx
import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq
from pydantic import BaseModel

from scout.config import Settings
from scout.errors import ConfigError, LLMOutputError, LLMQuotaError, LLMUnavailableError
from scout.llm import (
    ModelChain,
    build_llms,
    is_bad_output,
    model_name,
    read_calls_per_minute,
    structured_runnable,
)
from tests.fakes import FailingChatModel, failing_model, fake_model, tool_reply

QUESTION = [HumanMessage("What is the answer?")]


class Answer(BaseModel):
    value: int


# --- Fallbacks and the repair round ------------------------------------------------------
def test_first_model_answers():
    chain = ModelChain("test", (fake_model(tool_reply("Answer", {"value": 42})),))
    assert chain.invoke_structured(QUESTION, Answer) == Answer(value=42)


def test_bad_output_falls_back_to_the_next_model():
    bad = fake_model(tool_reply("Answer", {"value": "not a number"}))
    good = fake_model(tool_reply("Answer", {"value": 7}))
    assert ModelChain("test", (bad, good)).invoke_structured(QUESTION, Answer).value == 7


def test_outage_falls_back_to_the_next_model():
    good = fake_model(tool_reply("Answer", {"value": 3}))
    assert ModelChain("test", (failing_model(), good)).invoke_structured(QUESTION, Answer).value == 3


def test_repair_round_shows_the_model_its_rejected_answer():
    model = fake_model(tool_reply("Answer", {"value": "x"}), tool_reply("Answer", {"value": 5}))
    assert ModelChain("test", (model,)).invoke_structured(QUESTION, Answer).value == 5
    repair_prompt = model.prompts[1][-1].content
    assert "Your previous answer was" in repair_prompt and '"x"' in repair_prompt


def test_repair_round_skips_models_that_had_an_outage():
    down = failing_model()
    bad_then_good = fake_model(tool_reply("Answer", {"value": "x"}), tool_reply("Answer", {"value": 9}))
    assert ModelChain("test", (down, bad_then_good)).invoke_structured(QUESTION, Answer).value == 9
    assert down.calls == 1  # not called again in the repair round


def test_bad_output_after_repair_raises_output_error():
    model = fake_model(tool_reply("Answer", {"value": "x"}), tool_reply("Answer", {"value": "y"}))
    with pytest.raises(LLMOutputError):
        ModelChain("test", (model,)).invoke_structured(QUESTION, Answer)


def test_outage_everywhere_raises_without_a_repair_round():
    models = (failing_model(), failing_model())
    with pytest.raises(LLMUnavailableError):
        ModelChain("test", models).invoke_structured(QUESTION, Answer)
    assert [m.calls for m in models] == [1, 1]


def test_a_structured_answer_must_also_pass_the_check():
    """e.g. 'one reading per posting id I sent': a failed check is bad output, so the model sees
    its rejected answer and the reason in one repair round."""
    model = fake_model(tool_reply("Answer", {"value": 41}), tool_reply("Answer", {"value": 42}))

    def even(answer: Answer) -> None:
        if answer.value % 2:
            raise ValueError("the value must be even")

    assert ModelChain("test", (model,)).invoke_structured(QUESTION, Answer, check=even).value == 42
    repair_prompt = model.prompts[1][-1].content
    assert "the value must be even" in repair_prompt and '"value":41' in repair_prompt


def test_a_check_that_keeps_failing_is_an_output_error():
    model = fake_model(tool_reply("Answer", {"value": 1}), tool_reply("Answer", {"value": 3}))
    with pytest.raises(LLMOutputError):
        ModelChain("test", (model,)).invoke_structured(QUESTION, Answer, check=lambda a: int("odd"))


def test_tool_calls_are_required_when_tools_are_bound():
    no_call = fake_model(AIMessage(content="I would search for it."), tool_reply("search_jobs", {"q": "x"}))
    message = ModelChain("test", (no_call,)).invoke_tools(QUESTION, tools=[])
    assert message.tool_calls[0]["name"] == "search_jobs"  # produced by the repair round


# --- Error classification -----------------------------------------------------------------
def _groq_400(body: dict) -> groq.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat"))
    return groq.BadRequestError("Error code: 400", response=response, body=body)


@pytest.mark.parametrize("code", ["tool_use_failed", "json_validate_failed"])
def test_groq_malformed_output_counts_as_bad_output(code):
    assert is_bad_output(_groq_400({"error": {"code": code, "failed_generation": "{oops"}}))
    assert is_bad_output(_groq_400({"code": code}))  # SDKs differ in which level they keep


def test_other_groq_400s_are_not_bad_output():
    assert not is_bad_output(_groq_400({"error": {"code": "model_decommissioned"}}))
    assert not is_bad_output(ConnectionError("down"))


# --- Provider wiring (offline: dummy keys, no network) -----------------------------------
def test_groq_structured_output_uses_strict_json_schema(monkeypatch):
    seen: dict = {}

    def spy(self, schema, **kwargs):
        seen.update(kwargs)
        return RunnableLambda(lambda _: {"parsed": schema(value=1), "parsing_error": None, "raw": None})

    monkeypatch.setattr(ChatGroq, "with_structured_output", spy)
    model = ChatGroq(model="openai/gpt-oss-120b", api_key="test-groq")
    assert structured_runnable(model, Answer).invoke("hi") == Answer(value=1)
    assert seen == {"method": "json_schema", "strict": True, "include_raw": True}


def test_build_llms_needs_at_least_one_key(settings):
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        build_llms(settings)


def test_each_role_gets_its_documented_models_and_settings():
    s = Settings(_env_file=None, gemini_api_key="test-gemini", groq_api_key="test-groq")
    bundle = build_llms(s)
    assert [model_name(m) for m in bundle.reason.models] == [s.gemini_fast_model, s.groq_reason_model]
    assert [model_name(m) for m in bundle.extract.models] == [s.gemini_fast_model, s.groq_extract_model]
    assert [model_name(m) for m in bundle.brief.models] == [
        s.gemini_fast_model,  # fast first: gemini-3.8-flash timed out with structured output (D87)
        s.groq_reason_model,
        s.gemini_brief_model,
    ]
    reason_gemini, reason_groq = bundle.reason.models
    assert reason_gemini.reasoning_effort == "medium"  # tool calling needs some thinking
    assert bundle.extract.models[0].reasoning_effort == "minimal"
    assert bundle.brief.models[0].reasoning_effort == "medium"
    assert bundle.brief.models[2].reasoning_effort == "low"  # gemini-3.8-flash rejects "minimal"
    assert (reason_gemini.max_retries, reason_groq.max_retries) == (2, 1)
    assert bundle.extract.models[1].max_tokens == 4096  # a 20-posting batch answer


def test_missing_groq_key_leaves_gemini_only():
    s = Settings(_env_file=None, gemini_api_key="test-gemini", groq_api_key=None)
    assert len(build_llms(s).reason.models) == 1


# --- Phase 10: reading postings at scale ----------------------------------------------------
class RateLimitedModel(FailingChatModel):
    def _generate(self, *args, **kwargs):
        self.calls += 1
        raise ModelRateLimitError("429 RESOURCE_EXHAUSTED: quota exceeded")


def test_a_rate_limit_stops_a_reading_chain_without_trying_the_fallback():
    limited = RateLimitedModel(messages=iter([]), disable_streaming=True, cache=False)
    fallback = fake_model(tool_reply("Answer", {"value": 1}))
    chain = ModelChain("extract", (limited, fallback), stop_on_rate_limit=True)
    with pytest.raises(LLMQuotaError, match="resume in a minute"):
        chain.invoke_structured(QUESTION, Answer)
    assert fallback.prompts == []  # the slow fallback is never used for a quota (user decision)


def test_other_chains_still_fall_back_on_a_rate_limit():
    limited = RateLimitedModel(messages=iter([]), disable_streaming=True, cache=False)
    fallback = fake_model(tool_reply("Answer", {"value": 1}))
    assert ModelChain("brief", (limited, fallback)).invoke_structured(QUESTION, Answer).value == 1


def test_an_outage_still_falls_back_when_reading():
    fallback = fake_model(tool_reply("Answer", {"value": 2}))
    chain = ModelChain("extract", (failing_model(), fallback), stop_on_rate_limit=True)
    assert chain.invoke_structured_with_model(QUESTION, Answer) == (Answer(value=2), model_name(fallback))


def test_groq_reading_is_paced_by_tokens_not_requests():
    settings = Settings(_env_file=None, groq_api_key="gsk_test", batch_size=20, groq_tpm=8000, groq_rpm=8)
    assert 1.0 < read_calls_per_minute(settings) < 1.1  # about one 20-posting batch a minute
    bundle = build_llms(settings)
    [groq_reader] = bundle.extract.models
    assert groq_reader.rate_limiter.requests_per_second == pytest.approx(read_calls_per_minute(settings) / 60)
    assert bundle.extract.stop_on_rate_limit and not bundle.reason.stop_on_rate_limit


def test_failure_reasons_name_the_status_and_message_not_just_the_class():
    from scout.llm import failure_reason

    class ProviderError(Exception):
        status_code = 503

    reason = failure_reason(ProviderError("The model is overloaded. Please try again later.\nmore detail"))
    assert reason == "ProviderError, HTTP 503: The model is overloaded. Please try again later."
    assert failure_reason(ConnectionError()) == "ConnectionError"
    assert len(failure_reason(ValueError("x" * 500))) < 230
