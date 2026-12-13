"""Offline stand-ins for chat models, so tests need no API keys and no network.

LangChain's GenericFakeChatModel replays scripted messages but does not
support bind_tools() or with_structured_output() (verified). Overriding
bind_tools to return self is enough: the default with_structured_output binds
the schema as a tool and parses the scripted tool call.
"""

from __future__ import annotations

import html
import itertools
import re
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ToolFakeChatModel(GenericFakeChatModel):
    """Scripted fake that accepts bind_tools and records every prompt it receives, and what
    it was last bound to (so tests can check the planner really is bound to search_jobs)."""

    prompts: list[list[BaseMessage]] = []
    bound_tools: list[str] = []
    tool_choice: Any = None

    def bind_tools(
        self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any
    ) -> ToolFakeChatModel:
        self.bound_tools = [getattr(t, "name", None) or getattr(t, "__name__", str(t)) for t in tools]
        self.tool_choice = tool_choice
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


class ReadingFakeChatModel(GenericFakeChatModel):
    """The posting reader: answers each batch with one reading per <posting id> in the prompt.

    Every posting is read as the same job with nothing stated, unless `judge(id, text)`
    returns fields to change. `calls` counts the batches it answered.
    """

    judge: Any = None
    calls: int = 0

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.calls += 1
        readings = []
        for raw_id, text in re.findall(
            r'<posting id="([^"]*)">\n(.*?)</posting>', messages[-1].content, re.S
        ):
            reading = {"id": html.unescape(raw_id), "same_job": True, "seniority": "unknown", "skills": []}
            reading.update((self.judge(reading["id"], html.unescape(text)) if self.judge else None) or {})
            readings.append(reading)
        message = tool_reply("BatchReading", {"readings": readings}, "read")
        return ChatResult(generations=[ChatGeneration(message=message)])


def reading_model(judge: Callable[[str, str], dict | None] | None = None) -> ReadingFakeChatModel:
    return ReadingFakeChatModel(messages=iter([]), judge=judge, disable_streaming=True, cache=False)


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


def fake_bundle(
    reason_model: Any, plan_model: Any = None, extract_model: Any = None, brief_model: Any = None
) -> Any:
    """An LLMBundle with scripted intake, planning and posting reading. The brief role is down
    unless a model is given, so the brief's words come from Python's templates."""
    from scout.llm import LLMBundle, ModelChain

    return LLMBundle(
        reason=ModelChain("reason", (reason_model,)),
        plan=ModelChain("plan", (plan_model or default_planner(),)),
        extract=ModelChain(
            "extract", (extract_model or reading_model(),), stop_on_rate_limit=True
        ),  # as built
        brief=ModelChain("brief", (brief_model or failing_model(),)),
    )


def clear_bundle() -> Any:
    """A bundle whose intake LLM says "Data Analyst, Bangalore" is clear (used by skeleton tests)."""
    return fake_bundle(fake_model(assessment()))


class FakeSource:
    """An in-memory JobSource: Adzuna's title rule (all words, any order), 50 per page.

    `fail` maps a page number to an exception to raise, to test error handling.
    """

    name = "fake job source"

    def __init__(self, postings: Sequence[Any] = (), fail: dict[int, Exception] | None = None) -> None:
        self.postings = list(postings)
        self.fail = fail or {}
        self.calls: list[Any] = []

    def search(self, query: Any) -> Any:
        from scout.analysis.postings import title_matches
        from scout.sources.base import PAGE_SIZE, SearchPage

        self.calls.append(query)
        if query.page in self.fail:
            raise self.fail[query.page]
        matches = [p for p in self.postings if title_matches(query.title, p.title)]
        start = (query.page - 1) * PAGE_SIZE
        return SearchPage(total_matches=len(matches), postings=matches[start : start + PAGE_SIZE])


def adzuna_result(i: int, title: str = "Data Analyst", **extra: Any) -> dict[str, Any]:
    """A synthetic result shaped like Adzuna's (no real data is committed to the repo)."""
    result = {
        "__CLASS__": "Adzuna::API::Response::Job",
        "id": str(1000 + i),
        "title": title,
        "description": f"We are hiring a {title}. SQL and Python required&xa;&xa;Apply now",
        "created": f"2026-12-{10 - (i % 9):02d}T09:00:00Z",
        "redirect_url": f"https://www.adzuna.in/details/{1000 + i}?utm_medium=api&utm_source=APPID123",
        "adref": "eyJhbGciOi.tracking.token",
        "company": {"display_name": f"Company {i}", "__CLASS__": "Adzuna::API::Response::Company"},
        "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
        "category": {"label": "IT Jobs", "tag": "it-jobs"},
        "salary_is_predicted": "0",
    }
    return {**result, **extra}


class FakeResponse:
    """A requests.Response stand-in: a status, a JSON body (or an exception to raise) and text."""

    def __init__(self, status: int, body: Any = None, text: str = "") -> None:
        self.status_code, self._body, self.text = status, body, text

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    """A requests.Session stand-in replaying responses in order (the last one repeats)."""

    def __init__(self, *responses: Any) -> None:
        self.responses, self.calls = list(responses), []

    def get(self, url: str, params: dict, timeout: Any, allow_redirects: bool = True) -> Any:
        self.calls.append({"url": url, "params": params, "timeout": timeout, "redirects": allow_redirects})
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return response


class PagedSession(FakeSession):
    """Serves `results` 50 per page, like Adzuna. `crash_on` makes that call (1-based) raise."""

    def __init__(self, results: list[dict[str, Any]], crash_on: int | None = None) -> None:
        super().__init__()
        self.results, self.crash_on = results, crash_on

    def get(self, url: str, params: dict, timeout: Any, allow_redirects: bool = True) -> Any:
        self.calls.append({"url": url, "params": params, "timeout": timeout, "redirects": allow_redirects})
        if len(self.calls) == self.crash_on:
            raise RuntimeError("simulated crash in the middle of a search")
        page = int(url.rsplit("/", 1)[1])
        chunk = self.results[(page - 1) * 50 : page * 50]
        return FakeResponse(200, {"count": len(self.results), "results": chunk})


def postings(n: int, title: str = "Data Analyst", prefix: str = "p") -> list[Any]:
    """n distinct postings with the given title."""
    from scout.models import Posting

    return [Posting(id=f"{prefix}{i:04d}", title=title, company=f"Company {i % 7}") for i in range(n)]


def tool_reply(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    """A scripted assistant message with one tool call (also how structured output is faked)."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )
