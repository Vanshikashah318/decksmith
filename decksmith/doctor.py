"""`decksmith doctor`: check credentials and the provider features DeckSmith needs.

Each check is a tiny API call, so a full run never dies 10 minutes in on
something that could have been caught here.
"""

from __future__ import annotations

import io
import time
import traceback

from pydantic import BaseModel, Field

from .events import EventBus
from .providers import Provider, ToolResult, get_provider, image_part
from .store import Store
from .tools.registry import ToolContext, strict_schema, tool
from .tools.web import firecrawl_key, firecrawl_scrape, web_search, WebSearchInput


class AddInput(BaseModel):
    a: int = Field(description="first number")
    b: int = Field(description="second number")


@tool(description="Add two integers. Always use this tool for arithmetic.")
async def add(args: AddInput, ctx: ToolContext) -> int:
    return args.a + args.b


class Item(BaseModel):
    name: str
    note: str | None = Field(description="optional note, or null")


class Probe(BaseModel):
    title: str
    items: list[Item]


def _ok(label: str, detail: str = "") -> None:
    print(f"  ✓ {label}" + (f"  · {detail}" if detail else ""))


def _fail(label: str, e: BaseException) -> None:
    body = getattr(e, "body", None)
    msg = " ".join(f"{e} {body or ''}".split())[:400] or type(e).__name__
    hint = ""
    if any(k in msg.lower() for k in ("api key not valid", "valid api key", "api_key_invalid")):
        hint = "\n    → the API key is wrong; create one at https://aistudio.google.com/apikey"
    elif "not found" in msg.lower() and "model" in msg.lower():
        hint = "\n    → model unavailable; override with DECKSMITH_*_MODEL env vars"
    elif "429" in msg or "quota" in msg.lower() or "rate" in msg.lower():
        hint = "\n    → rate limit / quota; wait a minute (free tiers are per-minute and per-day)"
    print(f"  ✗ {label}: {type(e).__name__}: {msg}{hint}")


async def _check_model(llm: Provider, model: str) -> int:
    failures = 0
    sys = "You are a test harness. Follow instructions exactly."

    t0 = time.perf_counter()
    try:
        turn = await llm.complete(model=model, system=sys, effort="low", max_tokens=200,
                                  messages=[llm.user("Reply with exactly: OK")])
        via = f" (served by fallback {turn.model})" if turn.model and turn.model != model else ""
        _ok("plain completion", f"{turn.text.strip()[:20]!r} in {time.perf_counter() - t0:.1f}s{via}")
    except Exception as e:
        _fail("plain completion (and all fallbacks)", e)
        print("    → skipping the remaining checks for this model")
        return 1

    try:
        store = Store()
        ctx = ToolContext(run_id=store.create_run("doctor"), agent="doctor", store=store,
                          bus=EventBus())
        msgs = [llm.user("What is 1234 + 4321? Use the add tool, then state the answer.")]
        turn = await llm.complete(model=model, system=sys, messages=msgs, tools=[add],
                                  effort="low", max_tokens=1000)
        if not turn.tool_calls:
            raise AssertionError(f"model did not call the tool (said: {turn.text[:80]!r})")
        call = turn.tool_calls[0]
        result = await add(AddInput.model_validate(call.input), ctx)
        msgs += [turn.assistant_message, *llm.tool_results([ToolResult(call.id, str(result))])]
        turn2 = await llm.complete(model=model, system=sys, messages=msgs, tools=[add],
                                   effort="low", max_tokens=1000)
        if "5555" not in turn2.text.replace(",", ""):
            raise AssertionError(f"tool result not used (said: {turn2.text[:80]!r})")
        _ok("tool call round-trip")
    except Exception as e:
        failures += 1
        _fail("tool call round-trip", e)

    try:
        turn = await llm.complete(
            model=model, system=sys, effort="low", max_tokens=1000,
            output_schema=("Probe", strict_schema(Probe)),
            messages=[llm.user("Make a probe titled 'fruit' with two items: apple (note: red) "
                               "and pear (no note).")])
        from .agent.writer import _strip_fences
        p = Probe.model_validate_json(_strip_fences(turn.text))
        mode = "json_schema" if getattr(llm, "_json_schema_ok", True) else "json_object fallback"
        _ok("structured output (nested + optional)", f"{len(p.items)} items via {mode}")
    except Exception as e:
        failures += 1
        _fail("structured output", e)

    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (240, 120), "white")
        ImageDraw.Draw(img).text((90, 50), "73", fill="black", font_size=40)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        turn = await llm.complete(
            model=model, system=sys, effort="low", max_tokens=200,
            messages=[llm.user([{"type": "text", "text": "What number is in the image? Reply "
                                 "with just the number."}, image_part(buf.getvalue())])])
        if "73" not in turn.text:
            raise AssertionError(f"unexpected answer {turn.text[:40]!r}")
        _ok("image input")
    except Exception as e:
        failures += 1
        _fail("image input", e)
    return failures


async def _openrouter_quota() -> None:
    """Show the free-model daily request quota (50/day, or 1,000 after $10+ of credits)."""
    import os

    import httpx
    try:
        async with httpx.AsyncClient(timeout=15) as http:
            r = await http.get("https://openrouter.ai/api/v1/key", headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        data = r.json().get("data", {}) if r.status_code == 200 else {}
        q = data.get("free_model_daily_requests")
        if isinstance(q, dict):
            print(f"  free-model requests today: {q.get('used')}/{q.get('limit')} used, "
                  f"{q.get('remaining')} remaining (resets at midnight UTC)")
            if isinstance(q.get("limit"), int) and q["limit"] <= 50:
                print("  → on the 50/day tier: use `decksmith run ... --budget lite`")
        elif r.status_code != 200:
            print(f"  ✗ key check failed ({r.status_code}): {r.text[:200]}")
    except Exception as e:
        print(f"  · couldn't read key quota: {e}")
    print("  · note: this check plus the calls below use ~10 of your daily free requests")


async def run_doctor(provider: str | None = None) -> int:
    try:
        llm = get_provider(provider)
    except Exception as e:
        print(f"✗ provider setup: {e}")
        return 2
    print(f"provider: {llm.name}  (hosted web tools: {llm.supports_server_web})")
    failures = 0
    if llm.name == "openrouter":
        await _openrouter_quota()
    models = list(dict.fromkeys([llm.models.orchestrator, llm.models.writer,
                                 llm.models.worker, llm.models.critic]))
    for m in models:
        print(f"\nmodel {m}")
        try:
            failures += await _check_model(llm, m)
        except Exception:
            failures += 1
            traceback.print_exc()

    if not llm.supports_server_web:
        print("\nweb tools (client-side)")
        try:
            rows = await web_search(WebSearchInput(query="heat pump efficiency", max_results=2), None)
            _ok("web_search", rows[0]["url"][:60] if rows else "no results")
        except Exception as e:
            failures += 1
            _fail("web_search", e)
        if firecrawl_key():
            try:
                r = await firecrawl_scrape("https://example.com")
                _ok("firecrawl scrape", f"{r['title']!r}, {len(r['text'])} chars")
            except Exception as e:
                failures += 1
                _fail("firecrawl scrape (web_fetch will use the built-in fetcher)", e)
        else:
            print("  · firecrawl: not configured (optional; set FIRECRAWL_API_KEY)")

    print("\n" + ("all checks passed" if not failures else f"{failures} check(s) failed"))
    return 0 if not failures else 1
