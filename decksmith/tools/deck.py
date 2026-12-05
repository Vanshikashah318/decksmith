"""Deck tools for the orchestrator: submit an outline (validated), then render it."""

from __future__ import annotations

import shutil

from pydantic import BaseModel, Field

from ..config import DATA_DIR
from ..deck.schema import Outline
from ..deck.validate import validate_outline
from ..render import THEMES, build_deck as render_deck
from .registry import ToolContext, tool


class OutlineRejected(ValueError):
    pass


@tool(description="""
Submit the full deck outline. It is checked automatically: every bullet, chart and quote
must cite saved note ids, chart series lengths must match labels, and bullets must be
concise. If problems are found the call fails with the list of issues; fix them all and
submit the complete outline again. On success the outline is stored for build_deck.
""")
async def create_outline(args: Outline, ctx: ToolContext) -> dict:
    notes = ctx.store.query_notes(ctx.run_id, limit=10_000)
    issues = validate_outline(args, {n.id for n in notes}, ctx.extras.get("n_slides"))
    if issues:
        raise OutlineRejected("; ".join(str(i) for i in issues))
    ctx.extras["outline"] = args
    return {"ok": True, "slides": len(args.slides), "cited_notes": len(args.all_note_refs())}


class BuildDeckInput(BaseModel):
    theme: str = Field(description=f"Visual theme, one of: {', '.join(THEMES)}")


@tool(description="""
Render the most recently accepted outline to a .pptx file (with charts, a citation
footer on each slide, sources slides and speaker notes). Call it after create_outline
succeeds. Returns the file path, slide count and number of distinct sources.
""")
async def build_deck(args: BuildDeckInput, ctx: ToolContext) -> dict:
    outline: Outline | None = ctx.extras.get("outline")
    if outline is None:
        raise ValueError("no accepted outline yet; call create_outline first")
    if args.theme not in THEMES:
        raise ValueError(f"unknown theme {args.theme!r}; choose from {sorted(THEMES)}")
    out_dir = DATA_DIR / ctx.run_id
    notes = ctx.store.query_notes(ctx.run_id, limit=10_000)
    version = ctx.extras["deck_version"] = ctx.extras.get("deck_version", 0) + 1
    # Keep every revision (deck-v1, deck-v2, …) and keep deck.pptx as the latest copy.
    res = render_deck(outline, notes, out_dir / f"deck-v{version}.pptx", args.theme,
                      out_dir / "assets" / f"v{version}")
    shutil.copyfile(res.path, out_dir / "deck.pptx")
    deck_id = ctx.store.save_deck(ctx.run_id, outline.model_dump_json(), str(res.path), args.theme)
    await ctx.bus.emit(ctx.run_id, ctx.agent, "deck", deck_id=deck_id, path=str(res.path),
                       slides=res.n_slides)
    return {"deck_id": deck_id, "version": version, "path": str(res.path), "slides": res.n_slides,
            "sources": len(res.sources)}


DECK_TOOLS = [create_outline, build_deck]
