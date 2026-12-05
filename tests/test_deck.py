import asyncio
import json

import pytest
from pptx import Presentation

from decksmith.agent.writer import WriterError, write_outline
from decksmith.deck.schema import Bullet, ChartSeries, ChartSpec, Outline
from decksmith.deck.validate import validate_outline
from decksmith.demo import seed
from decksmith.events import EventBus
from decksmith.render import build_deck
from decksmith.render.preview import render_preview
from decksmith.store import Store
from decksmith.tools.deck import build_deck as build_deck_tool
from decksmith.tools.deck import create_outline
from decksmith.tools.registry import ToolContext, strict_schema
from tests.fakes import FakeClient, message, text


@pytest.fixture
def demo():
    store = Store()
    run_id, outline = seed(store)
    return store, run_id, outline


def ids(store, run_id):
    return {n.id for n in store.query_notes(run_id)}


# ── validation ──────────────────────────────────────────────────────────────
def test_demo_outline_is_clean(demo):
    store, run_id, outline = demo
    assert validate_outline(outline, ids(store, run_id), n_slides=7) == []


def test_validation_catches_grounding_and_layout_problems(demo):
    store, run_id, outline = demo
    bad = outline.model_copy(deep=True)
    bad.slides[4].bullets[0] = Bullet(text="Uncited claim", note_ids=[])
    bad.slides[4].bullets[1] = Bullet(text="Made-up cite", note_ids=["n999"])
    bad.slides[1].chart.series[0].values.pop()             # length mismatch
    bad.slides[3].chart.series.append(ChartSeries(name="x", values=[1, 2, 3]))  # 2-series pie
    bad.slides[0].layout = "bullets"
    kinds = {i.kind for i in validate_outline(bad, ids(store, run_id), n_slides=12)}
    assert {"uncited", "unknown_note", "chart", "layout", "count"} <= kinds


def test_outline_schema_is_strict():
    s = strict_schema(Outline)
    slide = s["$defs"]["SlideSpec"]
    assert slide["additionalProperties"] is False
    assert set(slide["required"]) == set(slide["properties"])
    assert slide["properties"]["layout"]["enum"][0] == "title"


# ── rendering ───────────────────────────────────────────────────────────────
def test_build_deck_structure(demo, tmp_path):
    store, run_id, outline = demo
    res = build_deck(outline, store.query_notes(run_id), tmp_path / "d.pptx", "midnight",
                     tmp_path / "assets")
    prs = Presentation(str(res.path))
    assert res.n_slides == len(prs.slides) == len(outline.slides) + 1   # + sources slide
    assert len(res.sources) == 5                                       # deduped by URL

    all_text = ["\n".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame)
                for s in prs.slides]
    assert "Heat pumps are going mainstream" in all_text[0]
    assert "[1]" in all_text[1] and "Sources:" in all_text[1]           # marker + footer
    assert all_text[-1].startswith("Sources")
    assert "https://example.org/market-report" in all_text[-1]

    pictures = [sh for sh in prs.slides[1].shapes if sh.shape_type == 13]
    assert len(pictures) == 1                                           # rendered chart
    notes = prs.slides[1].notes_slide.notes_text_frame.text
    assert "Evidence:" in notes and "“" in notes                        # quotes in notes


def test_both_themes_render_without_overflow(demo, tmp_path):
    store, run_id, outline = demo
    for theme in ("midnight", "paper"):
        res = build_deck(outline, store.query_notes(run_id), tmp_path / f"{theme}.pptx", theme,
                         tmp_path / "assets")
        paths, warnings = render_preview(res.path, tmp_path / theme)
        assert len(paths) == res.n_slides
        assert warnings == [], [str(w) for w in warnings]


def test_preview_flags_overflow(demo, tmp_path):
    store, run_id, outline = demo
    crowded = outline.model_copy(deep=True)
    # 26 words x 6 still fits once the font shrinks; 60 words x 6 can't.
    crowded.slides[4].bullets = [Bullet(text="word " * 60, note_ids=["n1"])] * 6
    res = build_deck(crowded, store.query_notes(run_id), tmp_path / "c.pptx")
    _, warnings = render_preview(res.path, tmp_path / "c")
    assert any(w.slide == 5 for w in warnings)


def test_sources_paginate(tmp_path):
    store = Store()
    run = store.create_run("t")
    refs = [f"n{store.add_note(run, 'r', 'q', f'c{i}', 'quote long enough here', f'https://s{i}.com', f'S{i}')[0]}"
            for i in range(14)]
    from decksmith.deck.schema import SlideSpec
    slide = SlideSpec(layout="bullets", title="t", subtitle=None,
                      bullets=[Bullet(text="x", note_ids=refs)], left_heading=None,
                      right_heading=None, right_bullets=[], chart=None, quote=None,
                      speaker_notes="")
    o = Outline(deck_title="d", subtitle="s", audience="a", slides=[slide])
    res = build_deck(o, store.query_notes(run), tmp_path / "p.pptx")
    assert res.n_slides == 3   # 1 content + 2 sources pages


# ── writer (structured output + revise loop) ────────────────────────────────
def _outline_json(outline: Outline) -> str:
    return outline.model_dump_json()


def test_writer_revises_until_clean(demo):
    store, run_id, outline = demo
    bad = outline.model_copy(deep=True)
    bad.slides[4].bullets[0] = Bullet(text="Uncited", note_ids=[])
    client = FakeClient(message(text(_outline_json(bad)), stop_reason="end_turn"),
                        message(text(_outline_json(outline)), stop_reason="end_turn"))
    res = asyncio.run(write_outline(client, store, EventBus(), run_id, "heat pumps", "x", 7,
                                    store.query_notes(run_id)))
    assert res.attempts == 2 and res.issues == []
    req1, req2 = client.requests
    assert req1["output_config"]["format"]["type"] == "json_schema"
    assert req1["output_config"]["effort"] == "high"
    feedback = req2["messages"][-1]["content"]
    assert "uncited" in feedback and "slide 5" in feedback
    assert "[n1]" in req1["messages"][0]["content"]              # notebook in the prompt


def test_writer_returns_remaining_issues_after_max_attempts(demo):
    store, run_id, outline = demo
    bad = outline.model_copy(deep=True)
    bad.slides[4].bullets[0] = Bullet(text="Uncited", note_ids=[])
    client = FakeClient(*[message(text(_outline_json(bad)), stop_reason="end_turn")] * 2)
    res = asyncio.run(write_outline(client, store, EventBus(), run_id, "t", "a", 7,
                                    store.query_notes(run_id), max_attempts=2))
    assert res.attempts == 2 and len(res.issues) == 1


def test_writer_refusal_raises(demo):
    store, run_id, _ = demo
    client = FakeClient(message(text(""), stop_reason="refusal"))
    with pytest.raises(WriterError):
        asyncio.run(write_outline(client, store, EventBus(), run_id, "t", "a", 7,
                                  store.query_notes(run_id)))


# ── deck tools (used by the orchestrator in M3) ─────────────────────────────
def test_create_outline_tool_rejects_then_build(demo, tmp_path, monkeypatch):
    import decksmith.tools.deck as deck_mod
    monkeypatch.setattr(deck_mod, "DATA_DIR", tmp_path)
    store, run_id, outline = demo
    ctx = ToolContext(run_id=run_id, agent="orch", store=store, bus=EventBus())

    bad = outline.model_copy(deep=True)
    bad.slides[2].bullets[0].note_ids = ["n404"]
    with pytest.raises(ValueError, match="n404"):
        asyncio.run(create_outline(bad, ctx))
    with pytest.raises(ValueError, match="create_outline first"):
        asyncio.run(build_deck_tool(build_deck_tool.input_model(theme="paper"), ctx))

    ok = asyncio.run(create_outline(outline, ctx))
    assert ok["ok"] and ok["slides"] == 7
    out = asyncio.run(build_deck_tool(build_deck_tool.input_model(theme="paper"), ctx))
    assert out["slides"] == 8 and (tmp_path / run_id / "deck.pptx").exists()
    assert json.loads(store.latest_deck(run_id)["outline_json"])["deck_title"]
