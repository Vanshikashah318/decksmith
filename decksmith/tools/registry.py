"""Tool registry: one Pydantic model per tool → strict JSON schema + validated dispatch.

    class SaveNoteInput(BaseModel):
        claim: str = Field(description="...")

    @tool(description="Save a fact ...")
    async def save_note(args: SaveNoteInput, ctx: ToolContext) -> dict: ...

The same model drives three things: the `input_schema` sent to Claude (with
`strict: true`), client-side validation of the model's tool input before we
run anything, and the typed `args` object the function receives.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, get_type_hints

from pydantic import BaseModel

from ..events import EventBus
from ..store import Store

# Keywords strict mode / structured outputs don't accept. Pydantic still
# enforces them client-side because we validate with the model.
_UNSUPPORTED = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                "minLength", "maxLength", "minItems", "maxItems", "pattern", "default", "title"}


@dataclass
class ToolContext:
    """Per-call dependencies handed to every tool function."""
    run_id: str
    agent: str
    store: Store
    bus: EventBus
    extras: dict[str, Any] = field(default_factory=dict)


ToolFn = Callable[[Any, ToolContext], Awaitable[Any] | Any]


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: ToolFn
    terminal: bool = False  # a successful call ends the agent loop

    def definition(self, *, eager_streaming: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": strict_schema(self.input_model),
            "strict": True,
        }
        if eager_streaming:
            d["eager_input_streaming"] = True
        return d

    async def __call__(self, args: BaseModel, ctx: ToolContext) -> Any:
        res = self.fn(args, ctx)
        return await res if inspect.isawaitable(res) else res


def tool(name: str | None = None, *, description: str, terminal: bool = False
         ) -> Callable[[ToolFn], Tool]:
    """Decorator: infer the input model from the first parameter's annotation."""
    def wrap(fn: ToolFn) -> Tool:
        hints = get_type_hints(fn)
        first = next(iter(inspect.signature(fn).parameters))
        model = hints.get(first)
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise TypeError(f"{fn.__name__}: first parameter must be a pydantic model")
        return Tool(name=name or fn.__name__, description=description.strip(),
                    input_model=model, fn=fn, terminal=terminal)
    return wrap


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema → strict-mode schema.

    Every object gets `additionalProperties: false` and lists all of its
    properties in `required` (optional fields are expressed as `X | None`).
    """
    schema = copy.deepcopy(model.model_json_schema())

    def walk(node: Any) -> None:
        """`node` is always a schema (never a name→schema mapping)."""
        if isinstance(node, list):
            for v in node:
                walk(v)
            return
        if not isinstance(node, dict):
            return
        for k in _UNSUPPORTED & node.keys():
            node.pop(k)
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for key, val in node.items():
            if key in ("properties", "$defs"):        # name → schema mappings
                for sub in val.values():
                    walk(sub)
            elif key in ("items", "anyOf", "allOf", "oneOf", "not"):
                walk(val)

    walk(schema)
    return schema
