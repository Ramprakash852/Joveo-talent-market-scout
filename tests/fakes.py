"""Offline stand-ins for chat models, so tests need no API keys and no network.

LangChain's GenericFakeChatModel replays scripted messages but does not
support bind_tools() or with_structured_output() (verified). Overriding
bind_tools to return self is enough: the default with_structured_output binds
the schema as a tool and parses the scripted tool call.
"""

from __future__ import annotations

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


def tool_reply(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    """A scripted assistant message with one tool call (also how structured output is faked)."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )
