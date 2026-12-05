"""OpenAI-compatible Chat Completions provider.

Works with any endpoint that speaks the OpenAI chat-completions protocol. The
default preset is the Gemini API free tier (Google's OpenAI-compatible endpoint).

Differences from the Claude provider, handled here:
  * there are no hosted web tools, so researchers get client-side web_search and
    web_fetch instead (see tools/web.py)
  * tool results are one `role: "tool"` message per call (no is_error flag,
    so errors are prefixed in the content)
  * structured output uses `response_format` json_schema, with an automatic
    fallback to json_object + schema-in-prompt if the endpoint rejects the schema
  * schemas are made more portable: $refs are inlined, and `strict` is not sent
    (inputs are validated client-side with Pydantic either way)
  * the assistant message is kept exactly as returned, so provider-specific
    extras (e.g. Gemini thought signatures on tool calls) round-trip
  * a concurrency cap and SDK retries/backoff protect free-tier rate limits
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import sys
import time
from typing import Any, Callable

import openai

from ..config import cost_usd
from ..models import Usage
from ..tools.registry import Tool
from .base import (Content, ModelSet, Provider, ProviderExhausted, ToolCall, ToolResult, Turn,
                   b64)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODELS = ModelSet(
    orchestrator=os.getenv("DECKSMITH_ORCHESTRATOR_MODEL", "gemini-4-hydrogen"),
    writer=os.getenv("DECKSMITH_WRITER_MODEL", "gemini-3.8-flash"),
    # Research makes the most requests, and free-tier quotas are per model per day,
    # so researchers use the fast lite model, keeping the others' quota for writing/review.
    worker=os.getenv("DECKSMITH_WORKER_MODEL", "gemini-3.5-flash-lite"),
    critic=os.getenv("DECKSMITH_CRITIC_MODEL", "gemini-3.8-flash"),
)
# If a model is overloaded (503), times out, is rate-limited or unavailable, try the next.
GEMINI_FALLBACKS = {
    "gemini-4-hydrogen": ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
    "gemini-3.8-flash": ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
    "gemini-3.5-flash-lite": ["gemini-3.8-flash", "gemini-4-hydrogen"],
}
DOWN_SECONDS = 120          # skip a failing model for this long before retrying it
EXHAUSTED_AFTER_S = 15 * 60  # a quota reset further away than this ends the run
_FALLBACK_ERRORS = (openai.InternalServerError, openai.APITimeoutError, openai.RateLimitError,
                    openai.NotFoundError, openai.APIConnectionError)

# DeckSmith effort → reasoning_effort (Gemini accepts minimal/low/medium/high)
EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace every {"$ref": "#/$defs/X"} with a copy of X and drop $defs."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = {**walk(copy.deepcopy(defs[name])),
                          **{k: v for k, v in node.items() if k != "$ref"}}
                return merged
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class OpenAICompatProvider(Provider):
    supports_server_web = False

    def __init__(self, *, name: str, api_key: str, base_url: str | None, models: ModelSet,
                 max_concurrency: int = 2, max_parallel_agents: int = 2,
                 reasoning_style: str | None = "reasoning_effort", client: Any = None,
                 fallbacks: dict[str, list[str]] | None = None,
                 on_fallback: Callable[[str], None] | None = None) -> None:
        """reasoning_style: "reasoning_effort" (top-level, Gemini/OpenAI),
        "openrouter" (nested `reasoning: {effort}`), or None (don't send).
        fallbacks: model → ordered alternatives tried when it's overloaded/unavailable."""
        self.name = name
        self.models = models
        self.max_parallel_agents = max_parallel_agents
        self.reasoning_style = reasoning_style
        # Few SDK retries + a moderate timeout, so an overloaded model hands off to a
        # fallback quickly instead of stalling the run for many minutes.
        self.client = client or openai.AsyncOpenAI(api_key=api_key, base_url=base_url,
                                                   max_retries=2, timeout=120)
        self.fallbacks = fallbacks or {}
        self.on_fallback = on_fallback or (lambda msg: print(f"[{name}] {msg}", file=sys.stderr))
        self._down: dict[str, float] = {}
        self._sem = asyncio.Semaphore(max_concurrency)
        self._json_schema_ok = True   # flips off if the endpoint rejects response_format schemas

    # ── messages ────────────────────────────────────────────────────────────
    def user(self, content: Content) -> dict[str, Any]:
        if isinstance(content, str):
            return {"role": "user", "content": content}
        parts = []
        for p in content:
            if p["type"] == "image":
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{p['media_type']};base64,{b64(p['data'])}"}})
            else:
                parts.append({"type": "text", "text": p["text"]})
        return {"role": "user", "content": parts}

    def tool_results(self, results: list[ToolResult], note: str | None = None
                     ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [
            {"role": "tool", "tool_call_id": r.tool_use_id,
             "content": ("ERROR: " + r.content) if r.is_error else r.content}
            for r in results]
        if note:
            msgs.append({"role": "user", "content": note})
        return msgs

    # ── one call ────────────────────────────────────────────────────────────
    async def complete(self, *, model, system, messages, tools=(), server_tools=(),
                       effort="high", max_tokens=32_000, output_schema=None) -> Turn:
        """Try `model`, then its fallbacks, skipping models that failed recently."""
        chain = [model, *self.fallbacks.get(model, [])]
        live = [m for m in chain if self._down.get(m, 0) <= time.monotonic()]
        if not live:
            self._raise_if_exhausted(chain)
            live = chain        # everything only briefly down: try again anyway
        last: Exception | None = None
        for i, m in enumerate(live):
            try:
                turn = await self._complete_one(m, system, messages, tools, effort,
                                                max_tokens, output_schema)
                self._down.pop(m, None)
                return turn
            except _FALLBACK_ERRORS as e:
                last = e
                wait = _retry_after(e) or DOWN_SECONDS   # honor "retry in 14h…" for daily quotas
                self._down[m] = time.monotonic() + wait
                if i + 1 < len(live):
                    self.on_fallback(f"{m} unavailable ({_short_err(e)}"
                                     + (f", quota resets in {_fmt(wait)}" if wait > DOWN_SECONDS else "")
                                     + f"); using {live[i + 1]}")
        self._raise_if_exhausted(chain)
        assert last is not None
        raise last

    def _raise_if_exhausted(self, chain: list[str]) -> None:
        now = time.monotonic()
        waits = [self._down.get(m, 0) - now for m in chain]
        if waits and min(waits) > EXHAUSTED_AFTER_S:
            raise ProviderExhausted(
                f"{self.name}: quota exhausted for {', '.join(chain)}; "
                f"earliest reset in {_fmt(min(waits))}", retry_after_s=min(waits))

    async def _complete_one(self, model, system, messages, tools, effort, max_tokens,
                            output_schema) -> Turn:
        sys_text = system
        req: dict[str, Any] = {"model": model}
        if tools:
            req["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description,
                "parameters": inline_refs(t.definition(eager_streaming=False)["input_schema"])}}
                for t in tools]
            req["tool_choice"] = "auto"
        if self.reasoning_style == "reasoning_effort":
            req["reasoning_effort"] = EFFORT.get(effort, "medium")
        elif self.reasoning_style == "openrouter":
            req["extra_body"] = {"reasoning": {"effort": EFFORT.get(effort, "medium")}}
        if output_schema:
            name, schema = output_schema
            if self._json_schema_ok:
                req["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": name, "schema": inline_refs(schema)}}
            else:
                req["response_format"] = {"type": "json_object"}
                sys_text = system + _schema_instructions(schema)

        async with self._sem:
            try:
                resp = await self.client.chat.completions.create(
                    messages=[{"role": "system", "content": sys_text}, *messages], **req)
                return self._to_turn(resp, model)
            except openai.BadRequestError as e:
                # Each recovery changes state, so the retry below can't loop forever.
                if output_schema and self._json_schema_ok and _mentions_schema(e):
                    self._json_schema_ok = False     # remember for the rest of the run
                elif "signature" in str(e).lower() and _has_extras(messages):
                    # A fallback model may reject another model's thought signatures:
                    # retry once with provider extras stripped from the history.
                    messages = _strip_extras(messages)
                else:
                    raise
        return await self._complete_one(model, system, messages, tools, effort,
                                        max_tokens, output_schema)

    def _to_turn(self, resp: Any, model: str) -> Turn:
        choice = resp.choices[0]
        msg = choice.message
        native = msg.model_dump(exclude_none=True)       # keeps extras (thought signatures)
        native["role"] = "assistant"
        calls = []
        for i, tc in enumerate(msg.tool_calls or []):
            call_id = tc.id or f"call_{i}"
            if not tc.id:
                native["tool_calls"][i]["id"] = call_id
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__unparseable_arguments__": tc.function.arguments}
            calls.append(ToolCall(call_id, tc.function.name, args))
        if not native.get("tool_calls"):
            native.pop("tool_calls", None)
        native.setdefault("content", msg.content or "")

        fr = choice.finish_reason
        stop = ("tool_use" if calls else
                "max_tokens" if fr == "length" else
                "refusal" if fr == "content_filter" else "end_turn")
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usage = Usage(input_tokens=(u.prompt_tokens or 0) - cached if u else 0,
                      output_tokens=(u.completion_tokens or 0) if u else 0,
                      cache_read_input_tokens=cached)
        usage.cost_usd = cost_usd(model, usage.input_tokens, usage.output_tokens, cached)
        return Turn(text=msg.content or "", tool_calls=calls, stop=stop, usage=usage,
                    assistant_message=native, model=model,
                    refusal_detail="content_filter" if fr == "content_filter" else None)


def _retry_after(e: Exception) -> float | None:
    """Seconds until retry from a 429: `retry-after` header or Gemini's 'retry in 14h26m0.8s'."""
    resp = getattr(e, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        ra = headers.get("retry-after")
        if ra:
            return float(ra)
        reset = headers.get("x-ratelimit-reset")        # OpenRouter: epoch milliseconds
        if reset:
            secs = float(reset) / 1000 - time.time()
            if secs > 0:
                return secs
    except (TypeError, ValueError):
        pass
    text = f"{e} {getattr(e, 'body', '')}"
    if re.search(r"per[- ]day|daily", text, re.I) and "retry in" not in text.lower():
        # daily cap with no explicit time (e.g. OpenRouter free-models-per-day): resets at 00:00 UTC
        now = time.gmtime()
        return 86400 - (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec)
    m = re.search(r"retry in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", text)
    if not m or not m.group(1):
        return None
    parts = {unit: num for num, unit in re.findall(r"([\d.]+)([hms])", m.group(1))}
    return (float(parts.get("h", 0)) * 3600 + float(parts.get("m", 0)) * 60
            + float(parts.get("s", 0))) or None


def _fmt(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}m" if h else f"{rem // 60}m{rem % 60:02d}s"


def _short_err(e: Exception) -> str:
    code = getattr(e, "status_code", None)
    return f"{code}" if code else type(e).__name__


def _has_extras(messages: list[dict[str, Any]]) -> bool:
    return any("extra_content" in tc for m in messages for tc in m.get("tool_calls", []) or [])


def _strip_extras(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{k: v for k, v in tc.items() if k != "extra_content"}
                                     for tc in m["tool_calls"]]}
        out.append(m)
    return out


def _mentions_schema(e: Exception) -> bool:
    s = str(e).lower()
    return any(k in s for k in ("response_format", "json_schema", "schema"))


def _schema_instructions(schema: dict[str, Any]) -> str:
    return ("\n\nRespond with ONLY a JSON object (no prose, no code fences) that validates "
            "against this JSON Schema:\n" + json.dumps(inline_refs(schema)))


def gemini_provider(api_key: str | None = None) -> OpenAICompatProvider:
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)")
    return OpenAICompatProvider(name="gemini", api_key=key, base_url=GEMINI_BASE_URL,
                                models=GEMINI_MODELS, fallbacks=GEMINI_FALLBACKS,
                                max_concurrency=int(os.getenv("DECKSMITH_MAX_CONCURRENCY", "2")),
                                max_parallel_agents=int(os.getenv("DECKSMITH_MAX_PARALLEL", "2")))


# ── OpenRouter ───────────────────────────────────────────────────────────────
# Free models (":free") are limited to 20 requests/min and 50/day, or 1,000/day
# once you've bought at least $10 of credits. Use `--budget lite` on the 50/day tier.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS = ModelSet(
    orchestrator=os.getenv("DECKSMITH_ORCHESTRATOR_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
    writer=os.getenv("DECKSMITH_WRITER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
    worker=os.getenv("DECKSMITH_WORKER_MODEL", "google/gemma-4-31b-it:free"),
    critic=os.getenv("DECKSMITH_CRITIC_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
)


def openrouter_provider(api_key: str | None = None) -> OpenAICompatProvider:
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY (https://openrouter.ai/keys)")
    return OpenAICompatProvider(name="openrouter", api_key=key, base_url=OPENROUTER_BASE_URL,
                                models=OPENROUTER_MODELS, reasoning_style="openrouter",
                                fallbacks={OPENROUTER_MODELS.orchestrator: [OPENROUTER_MODELS.worker],
                                           OPENROUTER_MODELS.worker: [OPENROUTER_MODELS.orchestrator]},
                                max_concurrency=int(os.getenv("DECKSMITH_MAX_CONCURRENCY", "2")),
                                max_parallel_agents=int(os.getenv("DECKSMITH_MAX_PARALLEL", "2")))
