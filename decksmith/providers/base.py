"""Provider-neutral LLM interface.

Agents never touch a vendor SDK directly. They call `Provider.complete()` and
get back a `Turn` with text, tool calls, a normalized stop reason and usage.
Each provider owns its message format: it builds user, assistant and
tool-result messages in its native shape, and the agent loop only appends them
to the history.

Normalized stop reasons: tool_use | end_turn | max_tokens | refusal | pause_turn
"""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..models import Usage
from ..tools.registry import Tool

# Neutral user content: a string, or a list of parts like
#   {"type": "text", "text": "..."}  /  {"type": "image", "media_type": "image/png", "data": b"..."}
Content = str | list[dict[str, Any]]


@dataclass
class ToolCall:
    id: str
    name: str
    input: Any


@dataclass
class ToolResult:
    tool_use_id: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    stop: str
    usage: Usage
    assistant_message: dict[str, Any]          # native message to append to history
    server_calls: list[tuple[str, Any]] = field(default_factory=list)
    refusal_detail: str | None = None
    model: str = ""                            # model that actually served the turn


class ProviderExhausted(RuntimeError):
    """Every model the request could use is out of quota for a long while (e.g. a
    free tier's daily limit). Agents must not swallow this as a tool error:
    the run stops and saved work (notes) can be resumed later."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class ModelSet:
    orchestrator: str
    writer: str
    worker: str      # researchers
    critic: str


class Provider(ABC):
    name: str
    models: ModelSet
    supports_server_web: bool = False   # hosted web_search / web_fetch tools
    max_parallel_agents: int = 5

    @abstractmethod
    async def complete(self, *, model: str, system: str, messages: list[dict[str, Any]],
                       tools: list[Tool] = (), server_tools: list[dict[str, Any]] = (),
                       effort: str = "high", max_tokens: int = 32_000,
                       output_schema: tuple[str, dict[str, Any]] | None = None) -> Turn: ...

    @abstractmethod
    def user(self, content: Content) -> dict[str, Any]: ...

    @abstractmethod
    def tool_results(self, results: list[ToolResult], note: str | None = None
                     ) -> list[dict[str, Any]]:
        """Native message(s) carrying one turn's tool results, plus an optional
        harness note (e.g. a step-budget warning) for the model to read."""


def image_part(data: bytes, media_type: str = "image/png") -> dict[str, Any]:
    return {"type": "image", "media_type": media_type, "data": data}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()
