"""Offline stand-ins for chat models, so tests need no API keys and no network.

LangChain's GenericFakeChatModel replays scripted messages but does not
support bind_tools() or with_structured_output() (verified). Overriding
bind_tools to return self is enough: the default with_structured_output binds
the schema as a tool and parses the scripted tool call.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage


class ToolFakeChatModel(GenericFakeChatModel):
    """Scripted fake that accepts bind_tools and records every prompt it receives."""

    prompts: list[list[BaseMessage]] = []

    def bind_tools(
        self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any
    ) -> ToolFakeChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.prompts.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class FailingChatModel(GenericFakeChatModel):
    """A fake whose every call fails like a provider outage, counting the calls."""

    calls: int = 0

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any) -> FailingChatModel:
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise ConnectionError("simulated provider outage")


def fake_model(*replies: AIMessage) -> ToolFakeChatModel:
    # disable_streaming: the fake's streaming path drops tool calls (verified).
    # cache=False: a global LLM cache must never replay scripted answers.
    return ToolFakeChatModel(messages=iter(replies), prompts=[], disable_streaming=True, cache=False)


def failing_model() -> FailingChatModel:
    return FailingChatModel(messages=iter([]), disable_streaming=True, cache=False)


def assessment(
    role: str | None = "Data Analyst",
    location: str | None = "Bangalore",
    country: str | None = "in",
    *,
    scope: str = "city",
    questions: list[dict[str, Any]] | None = None,
    assumptions: list[str] | None = None,
    seniority: str | None = None,
) -> AIMessage:
    """A scripted RequestAssessment, as the intake LLM would return it."""
    parsed = {
        "role": role,
        "location": location,
        "location_scope": scope,
        "country_code": country,
        "country_name": None,
        "seniority": seniority,
        "work_mode": None,
        "currency": None,
    }
    return tool_reply(
        "RequestAssessment",
        {"parsed": parsed, "questions": questions or [], "assumptions": assumptions or []},
    )


def question(
    topic: str, text: str, options: list[str], default: str, reason: str = "ambiguous"
) -> dict[str, Any]:
    return {"topic": topic, "reason": reason, "question": text, "options": options, "default": default}


def plan_reply(titles: tuple[str, ...] = ("Data Analyst",), where: str = "Bangalore") -> AIMessage:
    """A scripted search_jobs tool call, as the planner LLM would make it (its only arguments)."""
    queries = [{"title": t, "match": "title"} for t in titles]
    return tool_reply("search_jobs", {"queries": queries, "where": where}, "plan_call")


def default_planner(reply: AIMessage | None = None) -> ToolFakeChatModel:
    """A planner fake that answers every call with the same plan (Python anchors it to the request)."""
    return ToolFakeChatModel(
        messages=itertools.repeat(reply or plan_reply()), prompts=[], disable_streaming=True, cache=False
    )


def fake_bundle(reason_model: Any, plan_model: Any = None) -> Any:
    """An LLMBundle with scripted intake and planning; analysis and brief roles fail loudly if used."""
    from scout.llm import LLMBundle, ModelChain

    return LLMBundle(
        reason=ModelChain("reason", (reason_model,)),
        plan=ModelChain("plan", (plan_model or default_planner(),)),
        extract=ModelChain("extract", (failing_model(),)),
        brief=ModelChain("brief", (failing_model(),)),
    )


def clear_bundle() -> Any:
    """A bundle whose intake LLM says "Data Analyst, Bangalore" is clear (used by skeleton tests)."""
    return fake_bundle(fake_model(assessment()))


def tool_reply(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    """A scripted assistant message with one tool call (also how structured output is faked)."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )
