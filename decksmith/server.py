"""Local web UI: `decksmith serve` → http://127.0.0.1:8000

    POST /api/runs                     start a run (topic, audience, slides, theme, budget, provider)
    GET  /api/runs                     recent runs (history)
    GET  /api/runs/{id}                status, result, slides, download URL
    GET  /api/runs/{id}/events         live Server-Sent Events (replays history, then streams)
    GET  /api/runs/{id}/deck           download the latest .pptx
    GET  /api/runs/{id}/slides/{n}.png slide preview image
    GET  /api/config                   providers with keys configured, themes, defaults

Runs execute as asyncio tasks in this process. Every agent event goes onto the
same EventBus the CLI prints from, and here it's fanned out to SSE listeners.
The server binds to localhost only.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent.orchestrator import BUDGETS, run_orchestrator
from .config import DATA_DIR
from .events import Event, EventBus
from .providers import PROVIDERS, ProviderExhausted, get_provider
from .render import THEMES
from .render.preview import render_preview
from .store import Store

RUN_ID = re.compile(r"^[0-9a-f]{6,32}$")
MAX_FIELD = 400            # truncate long strings in events sent to the browser


class RunRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    audience: str = Field(default="a general professional audience", max_length=200)
    slides: int = Field(default=6, ge=3, le=15)
    theme: str = "midnight"
    budget: str = "lite"
    provider: str | None = None


@dataclass
class RunHandle:
    run_id: str
    request: RunRequest
    status: str = "running"          # running | done | failed | stopped
    events: list[dict[str, Any]] = field(default_factory=list)
    listeners: list[asyncio.Queue] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    slides: list[str] = field(default_factory=list)   # preview image URLs of the latest build
    started: float = field(default_factory=time.time)
    task: asyncio.Task | None = None


class RunManager:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.runs: dict[str, RunHandle] = {}

    def start(self, req: RunRequest) -> RunHandle:
        llm = get_provider(req.provider)          # raises early if the key is missing
        run_id = self.store.create_run(req.topic)
        h = RunHandle(run_id=run_id, request=req)
        self.runs[run_id] = h
        h.task = asyncio.create_task(self._run(h, llm))
        return h

    async def _publish(self, h: RunHandle, ev: dict[str, Any]) -> None:
        h.events.append(ev)
        for q in list(h.listeners):
            q.put_nowait(ev)

    async def _run(self, h: RunHandle, llm) -> None:
        bus = EventBus()

        async def forward(ev: Event) -> None:
            await self._publish(h, _slim(ev))
            if ev.type == "deck":                     # a new version was rendered
                await self._render_slides(h, ev.data["path"], ev.data.get("slides"))

        bus.subscribe(forward)
        try:
            # Everything is inside the try, so a failure always ends with run_finished
            # and never leaves the browser's event stream waiting forever.
            await self._publish(h, _ev(h.run_id, "system", "run_started",
                                       **{**h.request.model_dump(), "provider": llm.name}))
            res = await run_orchestrator(llm, self.store, bus, h.run_id, h.request.topic,
                                         h.request.audience, h.request.slides, h.request.theme,
                                         budget=h.request.budget)
            out = res.agent.output if isinstance(res.agent.output, dict) else {}
            h.result = {**out, "status": res.agent.status, "steps": res.agent.steps,
                        "notes": self.store.count_notes(h.run_id),
                        "usage": self.store.usage_by_agent(h.run_id)}
            h.status = "done" if res.agent.status == "finished" and out.get("deck_path") else "failed"
            if h.status == "failed" and not h.error:
                h.error = out.get("summary") or f"run ended with status {res.agent.status}"
        except ProviderExhausted as e:
            h.status, h.error = "stopped", (
                f"{e}. Your {self.store.count_notes(h.run_id)} research notes are saved; "
                f"finish later with:  decksmith build {h.run_id}   (or pick another provider)")
        except Exception as e:  # surface anything else to the UI instead of dying silently
            h.status, h.error = "failed", f"{type(e).__name__}: {e}"
        self.store.set_run_status(h.run_id, h.status)
        await self._publish(h, _ev(h.run_id, "system", "run_finished", status=h.status,
                                   error=h.error, result=h.result, slides=h.slides))

    async def _render_slides(self, h: RunHandle, pptx: str, n: int | None) -> None:
        path = Path(pptx)
        out_dir = path.with_name(path.stem + "-web")
        try:
            paths, warnings = await asyncio.to_thread(render_preview, path, out_dir, 1280)
        except Exception as e:
            await self._publish(h, _ev(h.run_id, "system", "error", message=f"preview failed: {e}"))
            return
        version = path.stem
        h.slides = [f"/api/runs/{h.run_id}/slides/{i}.png?v={version}" for i in range(1, len(paths) + 1)]
        await self._publish(h, _ev(h.run_id, "system", "slides", urls=h.slides, version=version,
                                   warnings=[str(w) for w in warnings]))

    def info(self, run_id: str) -> dict[str, Any]:
        run = self.store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")
        h = self.runs.get(run_id)
        deck = self.store.latest_deck(run_id)
        slides = h.slides if h else _existing_slides(run_id, deck)
        return {"run_id": run_id, "topic": run["topic"],
                "status": h.status if h else run["status"],
                "request": h.request.model_dump() if h else None,
                "result": h.result if h else None, "error": h.error if h else None,
                "notes": self.store.count_notes(run_id),
                "deck_url": f"/api/runs/{run_id}/deck" if deck and deck.get("path") else None,
                "slides": slides}


def _existing_slides(run_id: str, deck: dict | None) -> list[str]:
    """Slides for runs from earlier sessions (or the CLI): use any rendered preview on disk."""
    if not deck or not deck.get("path"):
        return []
    p = Path(deck["path"])
    for d in (p.with_name(p.stem + "-web"), p.with_name(p.stem + "-preview"),
              p.with_name("deck-preview")):
        imgs = sorted(d.glob("slide_*.png")) if d.is_dir() else []
        if imgs:
            return [f"/api/runs/{run_id}/slides/{i}.png?v={p.stem}" for i in range(1, len(imgs) + 1)]
    return []


def _ev(run_id: str, agent: str, type: str, **data: Any) -> dict[str, Any]:
    return {"run_id": run_id, "agent": agent, "type": type, "data": data, "ts": time.time()}


def _slim(ev: Event) -> dict[str, Any]:
    """Events can carry whole web pages (tool outputs); trim for the browser."""
    def trim(v: Any, depth: int = 0) -> Any:
        if isinstance(v, str):
            return v if len(v) <= MAX_FIELD else v[:MAX_FIELD] + "…"
        if isinstance(v, dict):
            return {k: trim(x, depth + 1) for k, x in list(v.items())[:30]} if depth < 4 else "…"
        if isinstance(v, list):
            return [trim(x, depth + 1) for x in v[:20]] if depth < 4 else "…"
        return v
    return {"run_id": ev.run_id, "agent": ev.agent, "type": ev.type,
            "data": trim(ev.data), "ts": ev.ts}


def create_app(store: Store | None = None) -> FastAPI:
    store = store or Store(DATA_DIR / "decksmith.db")
    mgr = RunManager(store)
    app = FastAPI(title="DeckSmith", docs_url="/api/docs")
    app.state.manager = mgr
    index_html = files("decksmith").joinpath("web/index.html").read_text()

    def check_id(run_id: str) -> str:
        if not RUN_ID.match(run_id):
            raise HTTPException(404, "unknown run")
        return run_id

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return index_html

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        keys = {"anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
                "gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                "openrouter": bool(os.getenv("OPENROUTER_API_KEY"))}
        default = os.getenv("DECKSMITH_PROVIDER") or next((p for p in ("anthropic", "gemini", "openrouter") if keys[p]), None)
        return {"providers": [{"name": p, "configured": keys[p]} for p in PROVIDERS],
                "default_provider": default, "themes": list(THEMES), "budgets": list(BUDGETS),
                "firecrawl": bool(os.getenv("FIRECRAWL_API_KEY"))}

    @app.post("/api/runs")
    async def start(req: RunRequest) -> dict[str, Any]:
        if req.theme not in THEMES or req.budget not in BUDGETS:
            raise HTTPException(400, "unknown theme or budget")
        if req.provider and req.provider not in PROVIDERS:
            raise HTTPException(400, "unknown provider")
        try:
            h = mgr.start(req)
        except RuntimeError as e:          # e.g. missing API key
            raise HTTPException(400, str(e))
        return {"run_id": h.run_id}

    @app.get("/api/runs")
    async def history() -> list[dict[str, Any]]:
        rows = store.list_runs(25)
        return [{**r, "status": mgr.runs[r["id"]].status if r["id"] in mgr.runs else r["status"],
                 "has_deck": store.latest_deck(r["id"]) is not None} for r in rows]

    @app.get("/api/runs/{run_id}")
    async def run_info(run_id: str) -> dict[str, Any]:
        return mgr.info(check_id(run_id))

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str) -> StreamingResponse:
        h = mgr.runs.get(check_id(run_id))
        if h is None:
            raise HTTPException(404, "run is not active in this server session")
        q: asyncio.Queue = asyncio.Queue()
        backlog = list(h.events)
        h.listeners.append(q)

        async def stream():
            try:
                for ev in backlog:
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
                if h.status != "running" and backlog and backlog[-1]["type"] == "run_finished":
                    return
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
                    if ev["type"] == "run_finished":
                        return
            finally:
                if q in h.listeners:
                    h.listeners.remove(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/runs/{run_id}/deck")
    async def deck(run_id: str) -> FileResponse:
        d = store.latest_deck(check_id(run_id))
        if not d or not d.get("path") or not Path(d["path"]).is_file():
            raise HTTPException(404, "no deck for this run yet")
        run = store.get_run(run_id)
        name = re.sub(r"[^A-Za-z0-9]+", "-", (run or {}).get("topic", "deck")).strip("-")[:60] or "deck"
        return FileResponse(d["path"], filename=f"{name}.pptx", media_type=(
            "application/vnd.openxmlformats-officedocument.presentationml.presentation"))

    @app.get("/api/runs/{run_id}/slides/{n}.png")
    async def slide(run_id: str, n: int) -> FileResponse:
        d = store.latest_deck(check_id(run_id))
        if not d or not d.get("path"):
            raise HTTPException(404, "no deck")
        p = Path(d["path"])
        for folder in (p.with_name(p.stem + "-web"), p.with_name(p.stem + "-preview"),
                       p.with_name("deck-preview")):
            img = folder / f"slide_{n:02d}.png"
            if img.is_file():
                return FileResponse(img, media_type="image/png")
        raise HTTPException(404, "slide not rendered")

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    print(f"DeckSmith UI → http://{host}:{port}   (Ctrl+C to stop)")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
