"""OpenAI-compatible (Gemini) provider + client-side web tools, offline."""

import asyncio
import json

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion

from decksmith.agent.loop import AgentConfig, AgentLoop
from decksmith.agent.researcher import researcher_config
from decksmith.events import EventBus
from decksmith.providers import ToolResult
from decksmith.providers.anthropic_provider import AnthropicProvider
from decksmith.providers.openai_compat import OpenAICompatProvider, inline_refs
from decksmith.deck.schema import Outline
from decksmith.store import Store
from decksmith.tools import web
from decksmith.tools.registry import ToolContext, strict_schema
from decksmith.tools.research import save_note, submit_findings
from tests.fakes import FakeClient

NOTE = {"claim": "Heat pumps deliver ~3 units of heat per unit of electricity.",
        "evidence_quote": "a seasonal coefficient of performance of about 3 is typical",
        "source_url": "https://example.org/a", "source_title": "A"}


def completion(content=None, tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def tc(id, name, args, **extra):
    return {"id": id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}, **extra}


class FakeOpenAI:
    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        outer = self

        class Completions:
            async def create(self, **req):
                outer.requests.append({**req, "messages": list(req["messages"])})
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        self.chat = type("Chat", (), {"completions": Completions()})()


def provider(client):
    from decksmith.providers.base import ModelSet
    return OpenAICompatProvider(name="test", api_key="k", base_url=None, client=client,
                                models=ModelSet("o", "w", "r", "c"))


def ctx():
    s = Store()
    return ToolContext(run_id=s.create_run("t"), agent="a", store=s, bus=EventBus(),
                       extras={"sub_question": "q"})


def test_agent_loop_runs_on_openai_compatible_provider():
    client = FakeOpenAI(
        completion(tool_calls=[tc("c1", "save_note", NOTE),
                               tc("c2", "save_note", {**NOTE, "source_url": "ftp://bad"})],
                   finish="tool_calls"),
        completion(tool_calls=[tc("c3", "submit_findings",
                                  {"summary": "s [n1]", "note_ids": ["n1"], "gaps": []})],
                   finish="tool_calls"),
    )
    c = ctx()
    res = asyncio.run(AgentLoop(provider(client),
                                AgentConfig("a", "r", "sys", tools=[save_note, submit_findings]),
                                c).run("go"))
    assert res.status == "finished" and res.output["note_ids"] == ["n1"]
    second = client.requests[1]["messages"]
    assert second[0] == {"role": "system", "content": "sys"}
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert tool_msgs[1]["content"].startswith("ERROR: ")          # error surfaced in-band
    assert client.requests[0]["tools"][0]["function"]["name"] == "save_note"
    assert client.requests[0]["reasoning_effort"] == "high"


def test_assistant_message_keeps_provider_extras():
    """e.g. Gemini thought signatures attached to tool calls must round-trip."""
    client = FakeOpenAI(completion(tool_calls=[tc("c1", "save_note", NOTE,
                                                   extra_content={"google": {"thought_signature": "sig"}})],
                                   finish="tool_calls"))
    turn = asyncio.run(provider(client).complete(model="m", system="s",
                                                 messages=[{"role": "user", "content": "x"}],
                                                 tools=[save_note]))
    assert turn.assistant_message["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"
    assert turn.stop == "tool_use" and turn.tool_calls[0].input == NOTE


def test_missing_tool_call_ids_are_filled_consistently():
    client = FakeOpenAI(completion(tool_calls=[tc("", "save_note", NOTE)], finish="tool_calls"))
    turn = asyncio.run(provider(client).complete(model="m", system="s", messages=[], tools=[save_note]))
    assert turn.tool_calls[0].id == "call_0" == turn.assistant_message["tool_calls"][0]["id"]


def test_unparseable_arguments_become_validation_errors():
    bad = {"id": "c1", "type": "function", "function": {"name": "save_note", "arguments": "{oops"}}
    client = FakeOpenAI(completion(tool_calls=[bad], finish="tool_calls"),
                        completion(content="giving up"))
    c = ctx()
    asyncio.run(AgentLoop(provider(client), AgentConfig("a", "r", "s", tools=[save_note]), c).run("go"))
    tool_msg = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][0]
    assert "INVALID_INPUT" in tool_msg["content"]


def test_structured_output_falls_back_to_json_object():
    req = httpx.Request("POST", "http://x")
    err = openai.BadRequestError("Invalid JSON schema in response_format",
                                 response=httpx.Response(400, request=req), body=None)
    client = FakeOpenAI(err, completion(content='```json\n{"a": 1}\n```'))
    p = provider(client)
    turn = asyncio.run(p.complete(model="m", system="sys", messages=[],
                                  output_schema=("X", {"type": "object"})))
    assert client.requests[0]["response_format"]["type"] == "json_schema"
    assert client.requests[1]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in client.requests[1]["messages"][0]["content"]
    assert p._json_schema_ok is False and "a" in turn.text


def test_finish_reasons_map_to_normalized_stops():
    for fr, stop in [("length", "max_tokens"), ("content_filter", "refusal"), ("stop", "end_turn")]:
        turn = asyncio.run(provider(FakeOpenAI(completion(content="x", finish=fr))).complete(
            model="m", system="s", messages=[]))
        assert turn.stop == stop


def test_inline_refs_removes_all_refs():
    flat = inline_refs(strict_schema(Outline))
    assert "$defs" not in flat and "$ref" not in json.dumps(flat)
    slide = flat["properties"]["slides"]["items"]
    assert slide["additionalProperties"] is False and "layout" in slide["properties"]


def test_message_builders():
    p = provider(FakeOpenAI())
    m = p.user([{"type": "text", "text": "hi"},
                {"type": "image", "media_type": "image/png", "data": b"\x89PNG"}])
    assert m["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    a = AnthropicProvider(FakeClient())
    assert a.user([{"type": "image", "media_type": "image/png", "data": b"x"}])["content"][0]["source"]["type"] == "base64"
    assert len(a.tool_results([ToolResult("1", "a"), ToolResult("2", "b", True)])) == 1
    assert len(p.tool_results([ToolResult("1", "a"), ToolResult("2", "b", True)])) == 2


def test_researcher_gets_client_web_tools_without_hosted_search():
    p = provider(FakeOpenAI())
    cfg = researcher_config(p)
    assert {t.name for t in cfg.tools} >= {"web_search", "web_fetch", "save_note"}
    assert cfg.server_tools == [] and cfg.model == "r"
    cfg2 = researcher_config(AnthropicProvider(FakeClient()))
    assert [t["name"] for t in cfg2.server_tools] == ["web_search", "web_fetch"]
    assert "web_search" not in {t.name for t in cfg2.tools}


# ── web tools ──────────────────────────────────────────────────────────────
def test_html_to_text_drops_scripts_and_boilerplate():
    html = ("<html><head><title>T  page</title><script>var x=1</script></head><body>"
            "<nav>Home About</nav><p>This is a real paragraph with enough words to keep.</p>"
            "<style>p{}</style><p>ok</p></body></html>")
    title, text = web.html_to_text(html)
    assert title == "T page" and "real paragraph" in text
    assert "var x" not in text and "Home About" not in text


@pytest.fixture
def mock_web(monkeypatch):
    def install(handler):
        monkeypatch.setattr(web, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(web, "assert_public_url", lambda u: (
        (_ for _ in ()).throw(ValueError(f"refusing to fetch non-public address {u}"))
        if "127.0.0.1" in u else None))
    return install


def test_redirect_to_private_address_is_blocked_before_request(mock_web):
    hits = []

    def handler(request):
        hits.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})

    mock_web(handler)
    with pytest.raises(ValueError, match="non-public"):
        asyncio.run(web.direct_fetch("https://public.example/x"))
    assert hits == ["https://public.example/x"]        # the private URL was never requested


def test_firecrawl_scrape_and_fallback(mock_web, monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.host == "api.firecrawl.dev":
            assert request.headers["authorization"] == "Bearer fc-test"
            body = json.loads(request.content)
            if body["url"].endswith("/good"):
                return httpx.Response(200, json={"success": True, "data": {
                    "markdown": "# Hello\nMarkdown body", "metadata": {
                        "title": "Good page", "url": "https://site.example/good"}}})
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text="<title>Direct</title><p>Directly fetched paragraph text here.</p>")

    mock_web(handler)
    good = asyncio.run(web.web_fetch(web.WebFetchInput(url="https://site.example/good"), None))
    assert good["via"] == "firecrawl" and good["title"] == "Good page" and "Markdown" in good["text"]
    fallback = asyncio.run(web.web_fetch(web.WebFetchInput(url="https://site.example/busy"), None))
    assert "via" not in fallback and fallback["title"] == "Direct"
    assert "/v2/scrape" in seen


def test_search_falls_back_to_firecrawl(mock_web, monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")

    async def ddg_down(q, n, attempts=3):
        raise RuntimeError("blocked")

    monkeypatch.setattr(web, "ddg_search", ddg_down)
    mock_web(lambda r: httpx.Response(200, json={"success": True, "data": {"web": [
        {"url": "https://a.example", "title": "A", "description": "d"}]}}))
    rows = asyncio.run(web.web_search(web.WebSearchInput(query="q", max_results=3), None))
    assert rows == [{"title": "A", "url": "https://a.example", "snippet": "d"}]


def test_openrouter_sends_nested_reasoning_and_free_models_cost_nothing(monkeypatch):
    from decksmith.config import cost_usd
    from decksmith.providers import get_provider
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DECKSMITH_PROVIDER", raising=False)
    p = get_provider()                                   # auto-detected from the key
    assert p.name == "openrouter" and p.models.worker.endswith(":free")
    fake = FakeOpenAI(completion(content="ok"))
    p.client = fake
    asyncio.run(p.complete(model=p.models.worker, system="s", messages=[], effort="xhigh"))
    req = fake.requests[0]
    assert req["extra_body"] == {"reasoning": {"effort": "high"}}
    assert "reasoning_effort" not in req
    assert cost_usd("google/gemma-4-31b-it:free", 10**6, 10**6) == 0.0


def test_overloaded_model_falls_back_and_is_skipped_for_a_while():
    req = httpx.Request("POST", "http://x")
    busy = openai.InternalServerError("high demand", response=httpx.Response(503, request=req),
                                      body=None)
    client = FakeOpenAI(busy, completion(content="from lite"), completion(content="again lite"))
    notes = []
    from decksmith.providers.base import ModelSet
    p = OpenAICompatProvider(name="t", api_key="k", base_url=None, client=client,
                             models=ModelSet("big", "big", "big", "big"),
                             fallbacks={"big": ["lite"]}, on_fallback=notes.append)
    t1 = asyncio.run(p.complete(model="big", system="s", messages=[]))
    t2 = asyncio.run(p.complete(model="big", system="s", messages=[]))
    assert t1.text == "from lite" and t1.model == "lite"
    assert [r["model"] for r in client.requests] == ["big", "lite", "lite"]   # big skipped 2nd time
    assert notes and "big unavailable (503); using lite" in notes[0]


def test_all_models_down_raises_last_error():
    req = httpx.Request("POST", "http://x")
    busy = lambda: openai.InternalServerError("x", response=httpx.Response(503, request=req), body=None)
    from decksmith.providers.base import ModelSet
    p = OpenAICompatProvider(name="t", api_key="k", base_url=None,
                             client=FakeOpenAI(busy(), busy()), models=ModelSet("a", "a", "a", "a"),
                             fallbacks={"a": ["b"]}, on_fallback=lambda m: None)
    with pytest.raises(openai.InternalServerError):
        asyncio.run(p.complete(model="a", system="s", messages=[]))


def test_rejected_thought_signatures_are_stripped_and_retried():
    req = httpx.Request("POST", "http://x")
    sig_err = openai.BadRequestError("Invalid thought signature", response=httpx.Response(400, request=req), body=None)
    client = FakeOpenAI(sig_err, completion(content="ok"))
    history = [{"role": "assistant", "content": "", "tool_calls": [
        {**tc("c1", "save_note", NOTE), "extra_content": {"google": {"thought_signature": "s"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"}]
    turn = asyncio.run(provider(client).complete(model="m", system="s", messages=history))
    assert turn.text == "ok"
    assert "extra_content" not in client.requests[1]["messages"][1]["tool_calls"][0]


def _quota_err(retry="14h26m0.8s"):
    req = httpx.Request("POST", "http://x")
    body = [{"error": {"code": 429, "message": "Quota exceeded for metric: ...free_tier_requests, "
                                              f"limit: 20 ... Please retry in {retry}."}}]
    return openai.RateLimitError("Error code: 429", response=httpx.Response(429, request=req), body=body)


def test_retry_after_parsing():
    from decksmith.providers.openai_compat import _retry_after
    assert _retry_after(_quota_err("14h26m0.8s")) == pytest.approx(14 * 3600 + 26 * 60 + 0.8)
    assert _retry_after(_quota_err("31.5s")) == pytest.approx(31.5)


def test_daily_quota_on_every_model_stops_the_run():
    from decksmith.agent.loop import AgentConfig, AgentLoop
    from decksmith.providers import ProviderExhausted
    from decksmith.providers.base import ModelSet
    client = FakeOpenAI(_quota_err(), _quota_err())
    p = OpenAICompatProvider(name="t", api_key="k", base_url=None, client=client,
                             models=ModelSet("a", "a", "a", "a"), fallbacks={"a": ["b"]},
                             on_fallback=lambda m: None)
    with pytest.raises(ProviderExhausted) as ei:
        asyncio.run(p.complete(model="a", system="s", messages=[]))
    assert ei.value.retry_after_s > 14 * 3600
    # later calls fail fast without touching the API
    with pytest.raises(ProviderExhausted):
        asyncio.run(p.complete(model="a", system="s", messages=[]))
    assert len(client.requests) == 2


def test_exhaustion_inside_a_tool_is_not_swallowed():
    from pydantic import BaseModel
    from decksmith.providers import ProviderExhausted
    from decksmith.tools.registry import tool

    class In(BaseModel):
        x: int

    @tool(description="calls a sub-agent")
    async def sub_agent(args: In, ctx):
        raise ProviderExhausted("quota gone", retry_after_s=3600)

    client = FakeOpenAI(completion(tool_calls=[tc("c1", "sub_agent", {"x": 1})], finish="tool_calls"))
    with pytest.raises(ProviderExhausted):
        asyncio.run(AgentLoop(provider(client), AgentConfig("a", "m", "s", tools=[sub_agent]),
                              ctx()).run("go"))


def test_short_rate_limit_still_falls_back_normally():
    client = FakeOpenAI(_quota_err("20s"), completion(content="ok"))
    from decksmith.providers.base import ModelSet
    p = OpenAICompatProvider(name="t", api_key="k", base_url=None, client=client,
                             models=ModelSet("a", "a", "a", "a"), fallbacks={"a": ["b"]},
                             on_fallback=lambda m: None)
    assert asyncio.run(p.complete(model="a", system="s", messages=[])).model == "b"


def test_openrouter_daily_limit_is_treated_as_exhausted():
    from decksmith.providers import ProviderExhausted
    from decksmith.providers.base import ModelSet
    from decksmith.providers.openai_compat import _retry_after
    req = httpx.Request("POST", "http://x")

    def daily():
        return openai.RateLimitError(
            "Error code: 429 - Rate limit exceeded: free-models-per-day. Add 10 credits to unlock "
            "1000 free model requests per day", response=httpx.Response(429, request=req), body=None)

    assert _retry_after(daily()) > 0
    hdr = openai.RateLimitError("x", response=httpx.Response(
        429, request=req, headers={"x-ratelimit-reset": str(int((__import__("time").time() + 7200) * 1000))}),
        body=None)
    assert 7000 < _retry_after(hdr) <= 7200
    p = OpenAICompatProvider(name="openrouter", api_key="k", base_url=None,
                             client=FakeOpenAI(daily(), daily()), models=ModelSet("a", "a", "a", "a"),
                             fallbacks={"a": ["b"]}, on_fallback=lambda m: None)
    if _retry_after(daily()) > 15 * 60:          # always true except in the 15 min before 00:00 UTC
        with pytest.raises(ProviderExhausted):
            asyncio.run(p.complete(model="a", system="s", messages=[]))
