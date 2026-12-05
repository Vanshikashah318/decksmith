"""Claude via the Anthropic SDK: streaming, adaptive thinking, per-agent effort,
prompt caching, server-side refusal fallback, hosted web search and fetch."""

from __future__ import annotations

import os
from typing import Any

import anthropic

from ..config import FALLBACK_BETA, cost_usd
from ..models import Usage
from ..tools.registry import Tool
from .base import Content, ModelSet, Provider, ToolCall, ToolResult, Turn, b64


def base_request(*, model: str, system: str, effort: str, max_tokens: int,
                 use_fallbacks: bool = True, output_format: dict[str, Any] | None = None
                 ) -> dict[str, Any]:
    output_config: dict[str, Any] = {"effort": effort}
    if output_format is not None:
        output_config["format"] = output_format
    req: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system}],
        thinking={"type": "adaptive", "display": "summarized"},
        output_config=output_config,
        cache_control={"type": "ephemeral"},  # auto-cache the growing prefix
    )
    if use_fallbacks:
        # On a policy decline the API re-runs the request on a default fallback model.
        req["betas"] = [FALLBACK_BETA]
        req["fallbacks"] = "default"
    return req


async def stream_final(client: anthropic.AsyncAnthropic, req: dict[str, Any]) -> Any:
    async with client.beta.messages.stream(**req) as stream:
        async for _ in stream:
            pass  # per-token events are available here for live UIs
        return await stream.get_final_message()


def usage_of(msg: Any, model: str) -> Usage:
    u = msg.usage
    step = Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )
    step.cost_usd = cost_usd(model, step.input_tokens, step.output_tokens,
                             step.cache_read_input_tokens, step.cache_creation_input_tokens)
    return step


MODELS = ModelSet(
    orchestrator=os.getenv("DECKSMITH_ORCHESTRATOR_MODEL", "claude-opus-5-5"),
    writer=os.getenv("DECKSMITH_WRITER_MODEL", "claude-opus-5-5"),
    worker=os.getenv("DECKSMITH_WORKER_MODEL", "claude-sonnet-5-5"),
    critic=os.getenv("DECKSMITH_CRITIC_MODEL", "claude-sonnet-5-5"),
)


class AnthropicProvider(Provider):
    name = "anthropic"
    supports_server_web = True
    max_parallel_agents = 5

    def __init__(self, client: Any = None, models: ModelSet = MODELS,
                 use_fallbacks: bool = True) -> None:
        # `client` is AsyncAnthropic or anything shaped like it (the tests use fakes)
        self.client = client if client is not None else anthropic.AsyncAnthropic()
        self.models = models
        self.use_fallbacks = use_fallbacks

    async def complete(self, *, model, system, messages, tools=(), server_tools=(),
                       effort="high", max_tokens=32_000, output_schema=None) -> Turn:
        fmt = ({"type": "json_schema", "schema": output_schema[1]} if output_schema else None)
        req = base_request(model=model, system=system, effort=effort, max_tokens=max_tokens,
                           use_fallbacks=self.use_fallbacks, output_format=fmt)
        tool_defs = [t.definition() for t in tools] + list(server_tools)
        if tool_defs:
            req["tools"] = tool_defs
        req["messages"] = messages
        msg = await self._stream_with_retry(req)

        text, calls, server = [], [], []
        for b in msg.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, b.input))
            elif b.type == "server_tool_use":
                server.append((b.name, b.input))
        stop = msg.stop_reason
        if stop not in ("tool_use", "end_turn", "max_tokens", "refusal", "pause_turn"):
            stop = "end_turn"
        detail = getattr(getattr(msg, "stop_details", None), "category", None)
        return Turn(text="".join(text) if output_schema else "\n".join(t for t in text if t.strip()),
                    tool_calls=calls, stop=stop, usage=usage_of(msg, model),
                    assistant_message={"role": "assistant", "content": msg.content},
                    server_calls=server, refusal_detail=detail)

    async def _stream_with_retry(self, req: dict[str, Any]) -> Any:
        retries = 0
        while True:
            try:
                return await stream_final(self.client, req)
            except ValueError:
                # Eager input streaming: a tool input the SDK couldn't parse at all.
                # There's no tool_use_id to answer, so re-issue (bounded).
                # Typed API errors aren't ValueError and propagate.
                retries += 1
                if retries > 2:
                    raise

    def user(self, content: Content) -> dict[str, Any]:
        if isinstance(content, str):
            return {"role": "user", "content": content}
        parts = []
        for p in content:
            if p["type"] == "image":
                parts.append({"type": "image", "source": {
                    "type": "base64", "media_type": p["media_type"], "data": b64(p["data"])}})
            else:
                parts.append(p)
        return {"role": "user", "content": parts}

    def tool_results(self, results: list[ToolResult], note: str | None = None
                     ) -> list[dict[str, Any]]:
        blocks = []
        for r in results:
            b: dict[str, Any] = {"type": "tool_result", "tool_use_id": r.tool_use_id,
                                 "content": r.content}
            if r.is_error:
                b["is_error"] = True
            blocks.append(b)
        if note:
            blocks.append({"type": "text", "text": note})   # text after tool_results is allowed
        # all results for one turn go back in ONE user message
        return [{"role": "user", "content": blocks}]
