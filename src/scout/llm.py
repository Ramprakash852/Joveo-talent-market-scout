"""Chat models per role, with an explicit cross-vendor fallback loop.

Roles (docs/DECISIONS.md D21):
  reason  - intake (read the request): Gemini flash-lite (thinking "medium") -> Groq gpt-oss-120b
  plan    - search planning (a search_jobs tool call): the same two models, as its own role
  extract - per-posting analysis:  Gemini flash-lite (thinking "minimal") -> Groq gpt-oss-20b
  brief   - the narrative:         flash-lite (thinking "medium") -> gpt-oss-120b -> Gemini 3.8 flash (D87)

Why our own loop instead of LangChain's `.with_fallbacks()` (D22):
with_fallbacks re-raises the FIRST error, so "Gemini was down and Groq
returned malformed JSON" looks like a plain outage. We must tell the two
apart. A model that answered badly gets one repair round (its rejected answer
and the reason are appended to the prompt); a model that had an outage does
not, because calling it again would only fail again and burn quota.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import groq
from langchain_core.exceptions import ModelRateLimitError, OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from scout.config import Settings
from scout.errors import ConfigError, LLMOutputError, LLMQuotaError, LLMUnavailableError
from scout.log import scrub

log = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Groq rejects a malformed tool call or invalid JSON with HTTP 400 and one of these codes.
# The model DID answer, so this is bad output (worth a repair round), not an outage.
_GROQ_BAD_OUTPUT_CODES = {"tool_use_failed", "json_validate_failed"}


def model_name(model: BaseChatModel) -> str:
    return str(getattr(model, "model", None) or getattr(model, "model_name", None) or type(model).__name__)


def _answer_text(message: AIMessage | None) -> str:
    """What the model actually said, for the repair prompt."""
    if message is None:
        return ""
    if message.tool_calls:
        return json.dumps([call["args"] for call in message.tool_calls], default=str)
    return message.content if isinstance(message.content, str) else json.dumps(message.content, default=str)


def failure_reason(exc: BaseException) -> str:
    """'GoogleAPIError, HTTP 503: The model is overloaded...': the class, the provider's status
    when it gives one, and the first line of its message, short and redacted (D86). The class
    name alone could not tell an overloaded model from a rejected parameter."""
    status = (
        getattr(exc, "status_code", None)
        or getattr(getattr(exc, "response", None), "status_code", None)
        or getattr(exc, "code", None)
    )
    first_line = next((line.strip() for line in str(exc).splitlines() if line.strip()), "")
    parts = [type(exc).__name__] + ([f"HTTP {status}"] if isinstance(status, int) else [])
    return ", ".join(parts) + (f": {scrub(first_line)[:200]}" if first_line else "")


def _groq_error_body(exc: Exception) -> dict[str, Any]:
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return {}
    return body.get("error") if isinstance(body.get("error"), dict) else body  # accept both shapes


def is_bad_output(exc: Exception) -> bool:
    """True when the model answered but the answer was unusable."""
    if isinstance(exc, OutputParserException):
        return True
    if isinstance(exc, groq.BadRequestError):
        code = getattr(exc, "code", None) or _groq_error_body(exc).get("code")
        return code in _GROQ_BAD_OUTPUT_CODES
    return False


def _rejected_answer(exc: Exception) -> str:
    if isinstance(exc, OutputParserException):
        return str(exc.llm_output or "")
    return str(_groq_error_body(exc).get("failed_generation") or "")


def _parsed_or_raise(out: dict[str, Any]) -> BaseModel:
    """include_raw=True never raises on bad output; raise so the chain can react."""
    if out.get("parsing_error") is not None or out.get("parsed") is None:
        raise OutputParserException(
            f"the answer did not match the required schema: {out.get('parsing_error')}",
            llm_output=_answer_text(out.get("raw")),
        )
    return out["parsed"]


def _tool_calls_checked(check: Callable[[AIMessage], None] | None) -> Callable[[AIMessage], AIMessage]:
    """The answer must call a tool, and pass `check` (e.g. argument validation). A failure is
    bad output, so the model gets the same one repair round as for structured output."""

    def run(message: AIMessage) -> AIMessage:
        if not message.tool_calls:
            raise OutputParserException(
                "the model answered without calling a tool", llm_output=_answer_text(message)
            )
        if check is not None:
            try:
                check(message)
            except ValueError as exc:  # includes pydantic.ValidationError
                raise OutputParserException(
                    f"the tool call was not valid: {exc}", llm_output=_answer_text(message)
                ) from exc
        return message

    return run


def _structured_checked(check: Callable[[Any], None] | None) -> Callable[[BaseModel], BaseModel]:
    """A parsed answer must also pass `check` (e.g. "exactly the ids I sent"). A failure is bad
    output, so the model gets the usual one repair round and is shown its rejected answer."""

    def run(parsed: BaseModel) -> BaseModel:
        if check is not None:
            try:
                check(parsed)
            except ValueError as exc:
                raise OutputParserException(
                    f"the answer was not valid: {exc}", llm_output=parsed.model_dump_json()
                ) from exc
        return parsed

    return run


def structured_runnable(model: BaseChatModel, schema: type[BaseModel]) -> Runnable:
    """Bind a schema the way each provider supports best (verified per provider)."""
    if isinstance(model, ChatGroq):
        # Groq's default (function calling) silently returns None when the model skips the
        # tool; json_schema + strict uses constrained decoding on gpt-oss models.
        bound = model.with_structured_output(schema, method="json_schema", strict=True, include_raw=True)
    else:
        bound = model.with_structured_output(schema, include_raw=True)  # Gemini: native JSON schema
    return bound | RunnableLambda(_parsed_or_raise)


@dataclass(frozen=True)
class _Attempt:
    model: BaseChatModel
    error: Exception


class _ChainFailed(Exception):
    def __init__(self, attempts: list[_Attempt]) -> None:
        super().__init__("; ".join(f"{model_name(a.model)}: {type(a.error).__name__}" for a in attempts))
        self.attempts = attempts

    @property
    def bad_output(self) -> list[_Attempt]:
        return [a for a in self.attempts if is_bad_output(a.error)]


def _repair_prompt(error: Exception) -> HumanMessage:
    rejected = _rejected_answer(error)[:1500]
    shown = f"Your previous answer was:\n{rejected}\n\n" if rejected else ""
    return HumanMessage(
        f"{shown}It was rejected because: {error}\nAnswer again, following the required format exactly."
    )


@dataclass(frozen=True)
class ModelChain:
    """Ordered models for one role: the primary first, then fallbacks."""

    role: str
    models: tuple[BaseChatModel, ...]
    # Reading postings: a rate limit or quota stops the run (resume later) instead of moving
    # on to a much slower fallback (user decision, D69).
    stop_on_rate_limit: bool = False
    # Which model answered each call, for evaluations. Parallel calls append in any order:
    # use invoke_structured_with_model to know which model answered ONE call.
    answered_by: list[str] = field(default_factory=list, compare=False)

    def _answered(self, model: BaseChatModel) -> str:
        name = model_name(model)
        self.answered_by.append(name)
        return name

    def _call(
        self, make: Callable[[BaseChatModel], Runnable], messages: Sequence[BaseMessage]
    ) -> tuple[Any, str]:
        """(the answer, the name of the model that gave it)."""
        attempts: list[_Attempt] = []
        for model in self.models:
            runnable = make(model)  # outside try: a bug in our own binding code must surface
            try:
                answer = runnable.invoke(list(messages))
            except Exception as exc:  # outage, quota, network or bad output: try the next model
                log.warning("%s: %s failed (%s)", self.role, model_name(model), failure_reason(exc))
                if self.stop_on_rate_limit and isinstance(exc, (ModelRateLimitError, groq.RateLimitError)):
                    raise LLMQuotaError(
                        f"{self.role}: {model_name(model)} reported its rate limit or free quota. If it was "
                        "the per-minute limit, resume in a minute; the free daily quota resets at "
                        "midnight Pacific time."
                    ) from None
                attempts.append(_Attempt(model, exc))
                continue
            return answer, self._answered(model)
        first = _ChainFailed(attempts)

        bad = first.bad_output
        if not bad:
            raise LLMUnavailableError(f"{self.role}: every model failed ({first})") from first
        # One repair round, only for models that answered badly. Each sees its own rejected
        # answer. The extra message also changes the LLM-cache key, so a cached bad answer is
        # not simply replayed (verified).
        retries: list[_Attempt] = []
        for attempt in bad:
            runnable = make(attempt.model)
            try:
                answer = runnable.invoke([*messages, _repair_prompt(attempt.error)])
                return answer, self._answered(attempt.model)
            except Exception as exc:
                log.warning(
                    "%s: repair by %s failed (%s)", self.role, model_name(attempt.model), failure_reason(exc)
                )
                retries.append(_Attempt(attempt.model, exc))
        second = _ChainFailed(retries)
        error_type = LLMOutputError if second.bad_output else LLMUnavailableError
        raise error_type(f"{self.role}: no valid answer after a repair round ({second})") from second

    def invoke_structured(
        self,
        messages: Sequence[BaseMessage],
        schema: type[SchemaT],
        *,
        check: Callable[[SchemaT], None] | None = None,
    ) -> SchemaT:
        """Return a validated `schema` instance that passes `check` (fallbacks + one repair round)."""
        return self.invoke_structured_with_model(messages, schema, check=check)[0]

    def invoke_structured_with_model(
        self,
        messages: Sequence[BaseMessage],
        schema: type[SchemaT],
        *,
        check: Callable[[SchemaT], None] | None = None,
    ) -> tuple[SchemaT, str]:
        """Like invoke_structured, plus the name of the model that answered this call."""
        checked = RunnableLambda(_structured_checked(check))
        return self._call(lambda m: structured_runnable(m, schema) | checked, messages)

    def invoke_tools(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[Any],
        *,
        tool_choice: str = "any",
        check: Callable[[AIMessage], None] | None = None,
    ) -> AIMessage:
        """Call with tools bound; the answer must contain a tool call that passes `check`."""
        validated = RunnableLambda(_tool_calls_checked(check))
        return self._call(lambda m: m.bind_tools(list(tools), tool_choice=tool_choice) | validated, messages)[
            0
        ]


@dataclass(frozen=True)
class LLMBundle:
    reason: ModelChain  # intake: read the request, propose questions (structured output)
    plan: ModelChain  # search planning: call the search_jobs tool
    extract: ModelChain  # per-posting analysis
    brief: ModelChain  # the narrative

    def unique_models(self) -> list[BaseChatModel]:
        seen: dict[str, BaseChatModel] = {}
        for chain in (self.reason, self.plan, self.extract, self.brief):
            for model in chain.models:
                seen.setdefault(model_name(model), model)
        return list(seen.values())


def _limiter(requests_per_minute: float) -> InMemoryRateLimiter:
    # Starts with an empty bucket: the first call per provider waits 60/rpm seconds (~6 s).
    return InMemoryRateLimiter(requests_per_second=requests_per_minute / 60, check_every_n_seconds=0.2)


# Reading postings, measured on real batches (Gemini usage metadata): about 500 tokens of
# instructions plus about 140 per posting (150 used here), and about 1,400 tokens of answer for 20.
READ_PROMPT_TOKENS = 500
READ_TOKENS_PER_POSTING = 150
READ_MAX_TOKENS = 4096  # room for a 20-posting answer plus the model's reasoning


def read_calls_per_minute(settings: Settings) -> float:
    """How often Groq may read a batch. Its free tier allows groq_tpm tokens a minute PER MODEL;
    assuming it counts the reserved answer tokens too, one 20-posting batch is about 7.6K tokens,
    so about one batch a minute (D68). A request-count limit alone would let 8 through and fail."""
    tokens = READ_PROMPT_TOKENS + settings.batch_size * READ_TOKENS_PER_POSTING + READ_MAX_TOKENS
    return min(settings.groq_rpm, settings.groq_tpm / tokens)


def build_llms(settings: Settings) -> LLMBundle:
    """Create every chat model once. Fallbacks are only added when their key is set.

    max_retries and max_tokens are fixed here; timeout and model ids come from
    Settings. All of them are part of the LLM-cache key, so changing any of
    them makes previously cached answers miss. No temperature on Gemini:
    current Flash models ignore it and warn on every call.
    """
    if not (settings.has("gemini_api_key") or settings.has("groq_api_key")):
        raise ConfigError("No LLM key configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env.")
    gemini_limit, groq_limit = _limiter(settings.gemini_rpm), _limiter(settings.groq_rpm)

    def gemini(model: str, thinking: str) -> BaseChatModel | None:
        if not settings.has("gemini_api_key"):
            return None
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=settings.gemini_api_key.get_secret_value(),
            thinking_level=thinking,
            max_retries=2,  # Gemini counts TOTAL attempts: 2 = one retry, then hand over to Groq
            timeout=settings.llm_timeout_s,
            rate_limiter=gemini_limit,
        )

    def groq_model(
        model: str, max_tokens: int, limiter: InMemoryRateLimiter | None = None
    ) -> BaseChatModel | None:
        if not settings.has("groq_api_key"):
            return None
        return ChatGroq(
            model=model,
            api_key=settings.groq_api_key.get_secret_value(),
            reasoning_effort="low",  # gpt-oss reasoning tokens count against the 8K tokens/minute limit
            max_tokens=max_tokens,  # keeps one call from using the whole free per-minute budget
            max_retries=1,  # Groq counts RETRIES: 1 = two attempts
            timeout=settings.llm_timeout_s,
            rate_limiter=limiter or groq_limit,
        )

    def chain(role: str, *models: BaseChatModel | None, stop_on_rate_limit: bool = False) -> ModelChain:
        return ModelChain(
            role, tuple(m for m in models if m is not None), stop_on_rate_limit=stop_on_rate_limit
        )

    fast, brief = settings.gemini_fast_model, settings.gemini_brief_model
    reasoning_gemini = gemini(fast, "medium")  # Google's guidance for tool calling: medium or high
    reasoning_groq = groq_model(settings.groq_reason_model, 2048)
    return LLMBundle(
        reason=chain("reason", reasoning_gemini, reasoning_groq),
        plan=chain("plan", reasoning_gemini, reasoning_groq),  # same models; its own role in logs and tests
        # Reading postings: Groq's model has its own token-paced limiter (D68), and a rate limit or
        # quota stops the run for a later resume instead of crawling on the fallback (D69).
        extract=chain(
            "extract",
            gemini(fast, "minimal"),
            groq_model(
                settings.groq_extract_model, READ_MAX_TOKENS, _limiter(read_calls_per_minute(settings))
            ),
            stop_on_rate_limit=True,
        ),
        # The brief: flash-lite first (about 11 s, measured). gemini-3.8-flash took over 60 s with
        # structured output and hit the deadline (HTTP 504), so it is now the last resort (D87).
        brief=chain(
            "brief",
            gemini(fast, "medium"),
            groq_model(settings.groq_reason_model, 4096),
            gemini(brief, "low") if brief != fast else None,  # gemini-3.8-flash rejects "minimal"
        ),
    )


def enable_llm_cache(settings: Settings) -> None:
    """Development only: identical LLM calls are answered from a local SQLite file."""
    import warnings

    from langchain_community.cache import SQLiteCache  # optional dependency, imported lazily
    from langchain_core.globals import set_llm_cache

    # Every cache read warns that loads()' default `allowed_objects` will change. The warning is
    # about deserializing untrusted data; this file is local and written only by this app.
    warnings.filterwarnings("ignore", message=r".*allowed_objects.*")
    settings.llm_cache_db.parent.mkdir(parents=True, exist_ok=True)
    set_llm_cache(SQLiteCache(database_path=str(settings.llm_cache_db)))


class Ping(BaseModel):
    ok: bool


def ping(model: BaseChatModel) -> tuple[bool, str]:
    """One tiny structured call, used by `scout doctor --live`.

    Uses a copy without the cache (a cached "ok" would hide a dead key) and
    without the rate limiter (so the time shown is the provider's latency).
    """
    probe = model.model_copy(update={"cache": False, "rate_limiter": None})
    started = time.perf_counter()
    try:
        result = structured_runnable(probe, Ping).invoke([HumanMessage("Health check. Reply with ok=true.")])
        return bool(result.ok), f"{time.perf_counter() - started:.1f}s"
    except Exception as exc:  # report, don't crash the doctor; redact BEFORE truncating
        return False, f"{type(exc).__name__}: {scrub(str(exc))[:160]}"
