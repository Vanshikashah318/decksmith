import asyncio
import json

import pytest
from pydantic import BaseModel

from decksmith.agent.loop import AgentConfig, AgentLoop
from decksmith.events import EventBus
from decksmith.store import Store
from decksmith.tools.registry import ToolContext, tool
from decksmith.tools.research import RESEARCH_TOOLS, save_note, submit_findings
from tests.fakes import FakeClient, message, server_tool_use, text, tool_use


def make_ctx(store=None):
    store = store or Store()
    run_id = store.create_run("topic")
    return ToolContext(run_id=run_id, agent="test", store=store, bus=EventBus(),
                       extras={"sub_question": "q"})


NOTE = {"claim": "Solid-state cells reached 400 Wh/kg in 2025.",
        "evidence_quote": "the prototype cell achieved 400 Wh/kg energy density",
        "source_url": "https://example.com/a", "source_title": "Example"}


def run(loop, prompt="go"):
    return asyncio.run(loop.run(prompt))


def test_parallel_tool_calls_return_in_single_user_message():
    client = FakeClient(
        message(tool_use("t1", "save_note", NOTE),
                tool_use("t2", "save_note", {**NOTE, "source_url": "https://example.com/b"}),
                stop_reason="tool_use"),
        message(text("done"), stop_reason="end_turn"),
    )
    ctx = make_ctx()
    res = run(AgentLoop(client, AgentConfig("a", "m", "sys", tools=[save_note]), ctx))

    assert res.status == "end_turn"
    second = client.requests[1]["messages"]
    results = second[-1]["content"]
    assert second[-1]["role"] == "user"
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(not r.get("is_error") for r in results)
    assert len(ctx.store.query_notes(ctx.run_id)) == 2


def test_tools_actually_run_concurrently():
    class In(BaseModel):
        i: int

    running, peak = 0, 0

    @tool(description="slow")
    async def slow(args: In, ctx):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return args.i

    client = FakeClient(
        message(*[tool_use(f"t{i}", "slow", {"i": i}) for i in range(3)], stop_reason="tool_use"),
        message(text("ok"), stop_reason="end_turn"),
    )
    run(AgentLoop(client, AgentConfig("a", "m", "s", tools=[slow]), make_ctx()))
    assert peak == 3


def test_invalid_input_and_unknown_tool_become_error_results():
    client = FakeClient(
        message(tool_use("t1", "save_note", {"claim": "x"}),          # missing fields
                tool_use("t2", "nope", {}),                            # unknown tool
                tool_use("t3", "save_note", {**NOTE, "source_url": "ftp://x"}),  # tool raises
                stop_reason="tool_use"),
        message(text("sorry"), stop_reason="end_turn"),
    )
    ctx = make_ctx()
    run(AgentLoop(client, AgentConfig("a", "m", "s", tools=[save_note]), ctx))
    results = client.requests[1]["messages"][-1]["content"]
    assert all(r["is_error"] for r in results)
    assert json.loads(results[0]["content"])["error"] == "INVALID_INPUT"
    assert "unknown tool" in json.loads(results[1]["content"])["message"]
    assert "http(s)" in json.loads(results[2]["content"])["message"]
    trace = ctx.store.tool_calls(ctx.run_id)
    assert len(trace) == 3 and all(t["is_error"] for t in trace)


def test_terminal_tool_ends_loop_with_output():
    client = FakeClient(
        message(tool_use("t1", "save_note", NOTE), stop_reason="tool_use"),
        message(tool_use("t2", "submit_findings",
                         {"summary": "s [n1]", "note_ids": ["n1"], "gaps": []}),
                stop_reason="tool_use"),
    )
    res = run(AgentLoop(client, AgentConfig("a", "m", "s", tools=RESEARCH_TOOLS), make_ctx()))
    assert res.status == "finished"
    assert res.output["note_ids"] == ["n1"]
    assert res.steps == 2


def test_terminal_tool_rejects_hallucinated_note_ids_then_recovers():
    client = FakeClient(
        message(tool_use("t1", "submit_findings",
                         {"summary": "s", "note_ids": ["n99"], "gaps": []}), stop_reason="tool_use"),
        message(tool_use("t2", "save_note", NOTE), stop_reason="tool_use"),
        message(tool_use("t3", "submit_findings",
                         {"summary": "s", "note_ids": ["n1"], "gaps": []}), stop_reason="tool_use"),
    )
    res = run(AgentLoop(client, AgentConfig("a", "m", "s", tools=RESEARCH_TOOLS), make_ctx()))
    first_result = client.requests[1]["messages"][-1]["content"][0]
    assert first_result["is_error"] and "n99" in first_result["content"]
    assert res.status == "finished"


def test_pause_turn_resends_without_extra_user_message():
    client = FakeClient(
        message(server_tool_use("web_search", {"query": "x"}), stop_reason="pause_turn"),
        message(text("done"), stop_reason="end_turn"),
    )
    run(AgentLoop(client, AgentConfig("a", "m", "s"), make_ctx()))
    msgs = client.requests[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]


def test_refusal_and_max_tokens_never_run_tools():
    for reason in ("refusal", "max_tokens"):
        client = FakeClient(message(tool_use("t1", "save_note", NOTE), stop_reason=reason))
        ctx = make_ctx()
        res = run(AgentLoop(client, AgentConfig("a", "m", "s", tools=[save_note]), ctx))
        assert res.status == reason
        assert ctx.store.query_notes(ctx.run_id) == []


def test_require_terminal_nudges_once():
    client = FakeClient(
        message(text("I think I'm done"), stop_reason="end_turn"),
        message(text("still not calling it"), stop_reason="end_turn"),
    )
    cfg = AgentConfig("a", "m", "s", tools=[submit_findings], require_terminal=True)
    res = run(AgentLoop(client, cfg, make_ctx()))
    assert res.status == "end_turn"
    assert "submit_findings" in client.requests[1]["messages"][-1]["content"]


def test_max_steps():
    client = FakeClient(*[message(tool_use(f"t{i}", "save_note", NOTE), stop_reason="tool_use")
                          for i in range(3)])
    res = run(AgentLoop(client, AgentConfig("a", "m", "s", tools=[save_note], max_steps=3),
                        make_ctx()))
    assert res.status == "max_steps" and res.steps == 3


def test_request_shape():
    client = FakeClient(message(text("hi"), stop_reason="end_turn"))
    cfg = AgentConfig("a", "claude-sonnet-5-5", "sys", tools=[save_note],
                      server_tools=[{"type": "web_search_20260209", "name": "web_search"}],
                      effort="medium")
    run(AgentLoop(client, cfg, make_ctx()))
    req = client.requests[0]
    assert req["thinking"]["type"] == "adaptive"
    assert req["output_config"] == {"effort": "medium"}
    assert req["fallbacks"] == "default" and req["betas"]
    assert req["cache_control"] == {"type": "ephemeral"}
    assert [t["name"] for t in req["tools"]] == ["save_note", "web_search"]
    assert "strict" not in req["tools"][1]  # server tools get no client-tool fields


def test_usage_and_cost_accumulate():
    client = FakeClient(
        message(tool_use("t1", "save_note", NOTE), stop_reason="tool_use"),
        message(text("done"), stop_reason="end_turn"),
    )
    res = run(AgentLoop(client, AgentConfig("a", "claude-opus-5-5", "s", tools=[save_note]),
                        make_ctx()))
    assert res.usage.input_tokens == 200 and res.usage.output_tokens == 100
    assert res.usage.cost_usd == pytest.approx((200 * 4 + 100 * 20) / 1e6)


def test_wrap_up_note_sent_near_step_limit():
    client = FakeClient(*[message(tool_use(f"t{i}", "save_note", {**NOTE, "claim": f"c{i}"}),
                                  stop_reason="tool_use") for i in range(4)])
    cfg = AgentConfig("a", "m", "s", tools=[save_note], max_steps=4, wrap_up_at=2,
                      wrap_up_message="{left} left, wrap up")
    run(AgentLoop(client, cfg, make_ctx()))
    last_user = [r["messages"][-1]["content"] for r in client.requests]
    texts = [[b.get("text") for b in c if b.get("type") == "text"] for c in last_user[1:]]
    assert texts == [[], ["2 left, wrap up"], ["1 left, wrap up"]]
