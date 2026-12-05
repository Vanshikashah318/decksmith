"""In-process event bus.

Every agent step (text, tool start/end, usage) is emitted here. The CLI renders
events to the terminal; later the FastAPI layer forwards them over SSE.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

Subscriber = Callable[["Event"], Awaitable[None] | None]


@dataclass
class Event:
    run_id: str
    agent: str
    type: str  # text | tool_start | tool_end | server_tool | usage | error | done
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


class EventBus:
    def __init__(self) -> None:
        self._subs: list[Subscriber] = []
        self.history: list[Event] = []

    def subscribe(self, fn: Subscriber) -> None:
        self._subs.append(fn)

    async def emit(self, run_id: str, agent: str, type: str, **data: Any) -> None:
        ev = Event(run_id=run_id, agent=agent, type=type, data=data)
        self.history.append(ev)
        for fn in self._subs:
            res = fn(ev)
            if inspect.isawaitable(res):
                await res


# ── terminal renderer ────────────────────────────────────────────────────────
_C = {"dim": "\033[2m", "cyan": "\033[36m", "green": "\033[32m",
      "red": "\033[31m", "yellow": "\033[33m", "reset": "\033[0m"}


def _c(color: str, s: str) -> str:
    return f"{_C[color]}{s}{_C['reset']}" if sys.stdout.isatty() else s


def _short(obj: Any, n: int = 110) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


def console_renderer(verbose: bool = False) -> Subscriber:
    def render(ev: Event) -> None:
        tag = _c("dim", f"[{ev.agent}]")
        d = ev.data
        if ev.type == "text" and verbose:
            print(f"{tag} {d['text']}")
        elif ev.type == "tool_start":
            print(f"{tag} {_c('cyan', '→ ' + d['tool'])} {_c('dim', _short(d['input']))}")
        elif ev.type == "tool_end":
            mark = _c("red", "✗") if d["is_error"] else _c("green", "✓")
            print(f"{tag} {mark} {d['tool']} {_c('dim', f'{d['duration_ms']}ms · ' + _short(d['output'], 80))}")
        elif ev.type == "server_tool":
            print(f"{tag} {_c('yellow', '⌁ ' + d['tool'])} {_c('dim', _short(d['input']))}")
        elif ev.type == "error":
            print(f"{tag} {_c('red', 'error:')} {d.get('message')}")
        elif ev.type == "wrap_up":
            print(f"{tag} {_c('yellow', f'⏳ {d['left']} turns left: told to save notes and submit')}")
        elif ev.type == "plan":
            print(f"{tag} {_c('green', 'plan')} " + _c("dim", d.get("rationale", "")))
            for i, q in enumerate(d["sub_questions"], 1):
                print(f"       {i}. {q}")
        elif ev.type == "spawn":
            print(f"{tag} {_c('green', 'spawning ' + str(len(d['researchers'])) + ' researchers in parallel')}")
        elif ev.type == "outline":
            n = len(d["issues"])
            status = _c("green", "clean") if not n else _c("yellow", f"{n} issue(s)")
            print(f"{tag} outline attempt {d['attempt']}: {d['slides']} slides, {status}")
        elif ev.type == "deck":
            print(f"{tag} {_c('green', 'rendered')} {d['path']} ({d['slides']} slides)")
        elif ev.type == "critique":
            color = "green" if d["verdict"] == "pass" else "yellow"
            print(f"{tag} {_c(color, f'score {d['score']}/10 · {d['verdict']}')} "
                  f"· {d['issues']} issue(s)")
    return render
