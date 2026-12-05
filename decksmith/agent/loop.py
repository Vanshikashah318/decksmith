"""The agent loop: one reusable, hand-written tool-use loop, independent of provider.

Every agent in DeckSmith (orchestrator, researchers) is this loop with a
different system prompt, tool set, model and effort level. The `Provider`
handles the vendor API. The loop only sees normalized `Turn`s.

Per turn:
  1. call the model (provider-specific: streaming, thinking, caching, etc.)
  2. append the provider-native assistant message to the history
  3. branch on the normalized stop reason:
       pause_turn  → a hosted tool (web search) paused; re-send as-is
       refusal     → stop, never run that turn's tools
       max_tokens  → a tool input may be truncated; don't run it
       tool_use    → validate + run ALL tool calls concurrently and return the
                     results together (one user message on Claude; one `tool`
                     message per call on OpenAI-compatible APIs)
       end_turn    → done (with one reminder if a terminal tool is required)
  4. a successful call to a `terminal` tool ends the loop with its output.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..models import Usage
from ..providers import Content, Provider, ProviderExhausted, ToolCall, ToolResult, as_provider
from ..tools.registry import Tool, ToolContext

MAX_RESULT_CHARS = 20_000


@dataclass
class AgentConfig:
    name: str
    model: str
    system: str
    tools: list[Tool] = field(default_factory=list)
    server_tools: list[dict[str, Any]] = field(default_factory=list)
    effort: str = "high"
    max_tokens: int = 64_000
    max_steps: int = 30
    # If the model ends its turn without calling a terminal tool, remind it once.
    require_terminal: bool = False
    # When this many turns remain, tell the model to wrap up (0 = off).
    wrap_up_at: int = 0
    wrap_up_message: str = ("You have {left} turn(s) left. Stop exploring: finish with what "
                            "you have and call your final tool now.")


@dataclass
class AgentResult:
    status: str                # finished | end_turn | refusal | max_steps | max_tokens
    output: Any = None         # return value of the terminal tool, if one was called
    text: str = ""             # final assistant text
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    messages: list[dict[str, Any]] = field(default_factory=list)


class AgentLoop:
    def __init__(self, llm: Provider | Any, cfg: AgentConfig, ctx: ToolContext):
        self.llm = as_provider(llm)
        self.cfg = cfg
        self.ctx = ctx
        self.tools = {t.name: t for t in cfg.tools}

    async def emit(self, type: str, **data: Any) -> None:
        await self.ctx.bus.emit(self.ctx.run_id, self.cfg.name, type, **data)

    def _record_usage(self, usage: Usage, total: Usage) -> None:
        total.add(usage)
        self.ctx.store.log_usage(self.ctx.run_id, self.cfg.name, self.cfg.model,
                                 usage.input_tokens, usage.output_tokens,
                                 usage.cache_read_input_tokens,
                                 usage.cache_creation_input_tokens, usage.cost_usd)

    # ── one tool call ───────────────────────────────────────────────────────
    async def _run_tool(self, call: ToolCall) -> tuple[ToolResult, Tool | None, Any]:
        """Validate and execute one tool call. Never raises: failures become error
        results so the model can see what went wrong and recover."""
        t0 = time.perf_counter()
        tool = self.tools.get(call.name)
        await self.emit("tool_start", tool=call.name, id=call.id, input=call.input)
        output: Any
        is_error = False
        try:
            if tool is None:
                raise LookupError(f"unknown tool {call.name!r}; available: {sorted(self.tools)}")
            args = tool.input_model.model_validate(call.input)
            output = await tool(args, self.ctx)
        except ProviderExhausted:
            raise   # out of quota: stop the whole run (saved notes survive)
        except ValidationError as e:
            is_error = True
            output = {"error": "INVALID_INPUT", "input": call.input,
                      "details": e.errors(include_url=False, include_context=False)}
        except Exception as e:  # tool bug or bad argument: report it to the model
            is_error = True
            output = {"error": type(e).__name__, "message": str(e)}

        ms = int((time.perf_counter() - t0) * 1000)
        content = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        if len(content) > MAX_RESULT_CHARS:
            content = content[:MAX_RESULT_CHARS] + "\n…[truncated]"
        self.ctx.store.log_tool_call(self.ctx.run_id, self.cfg.name, call.name,
                                     call.input, output, is_error, ms)
        await self.emit("tool_end", tool=call.name, id=call.id, is_error=is_error,
                        duration_ms=ms, output=output)
        return ToolResult(call.id, content, is_error), (None if is_error else tool), output

    # ── the loop ────────────────────────────────────────────────────────────
    async def run(self, user_content: Content) -> AgentResult:
        messages: list[dict[str, Any]] = [self.llm.user(user_content)]
        res = AgentResult(status="max_steps", messages=messages)
        nudged = False

        while res.steps < self.cfg.max_steps:
            res.steps += 1
            turn = await self.llm.complete(
                model=self.cfg.model, system=self.cfg.system, messages=messages,
                tools=self.cfg.tools, server_tools=self.cfg.server_tools,
                effort=self.cfg.effort, max_tokens=self.cfg.max_tokens)
            self._record_usage(turn.usage, res.usage)
            messages.append(turn.assistant_message)

            if turn.text.strip():
                res.text = turn.text
                await self.emit("text", text=turn.text)
            for name, inp in turn.server_calls:
                await self.emit("server_tool", tool=name, input=inp)

            if turn.stop == "pause_turn":
                continue  # the server resumes from the trailing server_tool_use block
            if turn.stop == "refusal":
                await self.emit("error", message=f"refusal: {turn.refusal_detail}")
                res.status = "refusal"
                return res
            if turn.stop == "max_tokens":
                # A truncated tool input can still parse as a valid partial object.
                res.status = "max_tokens"
                await self.emit("error", message="hit max_tokens; tool calls in this turn not run")
                return res
            if not turn.tool_calls:
                terminal = [t.name for t in self.cfg.tools if t.terminal]
                if self.cfg.require_terminal and terminal and not nudged:
                    nudged = True
                    messages.append(self.llm.user(
                        f"You ended without calling {terminal[0]}. Call it now "
                        "to hand back your results."))
                    continue
                res.status = "end_turn"
                return res

            # Parallel tool execution; all results go back together.
            outcomes = await asyncio.gather(*(self._run_tool(c) for c in turn.tool_calls))
            left = self.cfg.max_steps - res.steps
            note = None
            if self.cfg.wrap_up_at and 0 < left <= self.cfg.wrap_up_at:
                note = self.cfg.wrap_up_message.format(left=left)
                if left == self.cfg.wrap_up_at:
                    await self.emit("wrap_up", left=left)
            messages.extend(self.llm.tool_results([r for r, _, _ in outcomes], note=note))

            for _, tool, output in outcomes:
                if tool is not None and tool.terminal:
                    res.status, res.output = "finished", output
                    await self.emit("done", output=output)
                    return res

        await self.emit("error", message=f"stopped after max_steps={self.cfg.max_steps}")
        return res
