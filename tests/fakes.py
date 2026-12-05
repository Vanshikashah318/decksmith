"""A scripted stand-in for AsyncAnthropic so the loop can be tested offline."""

from __future__ import annotations

import copy
from types import SimpleNamespace as NS
from typing import Any


def text(t: str) -> NS:
    return NS(type="text", text=t)


def tool_use(id: str, name: str, input: dict) -> NS:
    return NS(type="tool_use", id=id, name=name, input=input)


def server_tool_use(name: str, input: dict) -> NS:
    return NS(type="server_tool_use", id="srv_" + name, name=name, input=input)


def message(*content: NS, stop_reason: str) -> NS:
    return NS(content=list(content), stop_reason=stop_reason, stop_details=None,
              usage=NS(input_tokens=100, output_tokens=50,
                       cache_read_input_tokens=0, cache_creation_input_tokens=0))


class _Stream:
    def __init__(self, msg: NS) -> None:
        self._msg = msg

    async def __aenter__(self) -> "_Stream":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def __aiter__(self) -> "_Stream":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_message(self) -> NS:
        return self._msg


class _SlowStream(_Stream):
    """Yields to the event loop so concurrent agents really interleave."""

    def __init__(self, msg_or_fn: Any, req: dict, router: "RouterClient", key: str) -> None:
        super().__init__(None)
        self._src, self._req, self._router, self._key = msg_or_fn, req, router, key

    async def get_final_message(self) -> NS:
        r = self._router
        r.active[self._key.split(":")[0]] = r.active.get(self._key.split(":")[0], 0) + 1
        kind = self._key.split(":")[0]
        r.peak[kind] = max(r.peak.get(kind, 0), r.active[kind])
        import asyncio
        await asyncio.sleep(0.02)
        r.active[kind] -= 1
        return self._src(self._req) if callable(self._src) else self._src


class RouterClient:
    """Routes each request to a per-agent script.

    `route(req)` returns a key such as "researcher:Q1". A script entry is
    either a message or a callable(req) -> message, which is handy when the
    reply depends on earlier tool results (for example note ids).
    """

    def __init__(self, route, scripts: dict[str, list]) -> None:
        self.route = route
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.active: dict[str, int] = {}
        self.peak: dict[str, int] = {}
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **req: Any) -> _SlowStream:
        key = self.route(req)
        req = {**req, "messages": copy.copy(req["messages"])}
        self.requests.append((key, req))
        if not self.scripts.get(key):
            raise AssertionError(f"no scripted response left for {key!r}")
        return _SlowStream(self.scripts[key].pop(0), req, self, key)

    def calls(self, key_prefix: str) -> list[dict[str, Any]]:
        return [r for k, r in self.requests if k.startswith(key_prefix)]


class FakeClient:
    """`client.beta.messages.stream(**req)` returns the next scripted message."""

    def __init__(self, *script: NS) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **req: Any) -> _Stream:
        # Snapshot: the loop mutates `messages` after the call.
        self.requests.append({**req, "messages": copy.copy(req["messages"])})
        if not self.script:
            raise AssertionError("FakeClient ran out of scripted responses")
        return _Stream(self.script.pop(0))
