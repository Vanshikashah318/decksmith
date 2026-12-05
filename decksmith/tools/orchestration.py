"""Orchestrator tools: plan, fan out to researchers, delegate writing, critique, finish.

Most of these tools are other agents. `spawn_researchers` runs N researcher
loops concurrently, `draft_outline` drives the writer session, and
`review_deck` calls the multimodal critic. Each sub-agent keeps its own
context, and only a compact summary comes back to the orchestrator.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ..agent.critic import Critique, review_deck as run_critic
from ..agent.researcher import run_researcher
from ..agent.writer import WriterSession
from ..deck.schema import Outline
from ..providers import Provider, ProviderExhausted
from .registry import ToolContext, tool

MAX_RESEARCHERS = 8     # total per run, across all spawn rounds
MAX_PARALLEL = 5
MAX_REVIEWS = 2


@dataclass
class RunState:
    """Shared, mutable state for one orchestrated run (lives in ctx.extras['state'])."""
    llm: Provider
    topic: str
    audience: str
    n_slides: int
    theme: str
    sub_questions: list[str] = field(default_factory=list)
    researchers: int = 0
    writer: WriterSession | None = None
    critiques: list[Critique] = field(default_factory=list)
    researcher_kw: dict[str, Any] = field(default_factory=dict)
    critic_kw: dict[str, Any] = field(default_factory=dict)
    writer_kw: dict[str, Any] = field(default_factory=dict)
    max_researchers: int = MAX_RESEARCHERS
    max_reviews: int = MAX_REVIEWS


def _state(ctx: ToolContext) -> RunState:
    return ctx.extras["state"]


# ── plan ─────────────────────────────────────────────────────────────────────
class PlanInput(BaseModel):
    sub_questions: list[str] = Field(description="3-5 focused, non-overlapping research questions")
    rationale: str = Field(description="One or two sentences on how these cover the deck's story")


@tool(description="""
Record the research plan: 3-5 focused sub-questions that together cover what this
audience needs (for example context and current state, key numbers and trends, main
players or approaches, challenges and debate, outlook). Call this first, before
spawning researchers.
""")
async def create_research_plan(args: PlanInput, ctx: ToolContext) -> dict:
    qs = [q.strip() for q in args.sub_questions if q.strip()]
    if not 2 <= len(qs) <= 6:
        raise ValueError(f"plan needs 2-6 sub-questions, got {len(qs)}")
    _state(ctx).sub_questions = qs
    await ctx.bus.emit(ctx.run_id, ctx.agent, "plan", sub_questions=qs, rationale=args.rationale)
    return {"ok": True, "sub_questions": qs,
            "next": "call spawn_researchers with these questions in a single call"}


# ── spawn researchers (parallel fan-out) ─────────────────────────────────────
class SpawnInput(BaseModel):
    sub_questions: list[str] = Field(description="Questions to research, one researcher each; "
                                                 "they run in parallel")


@tool(description=f"""
Launch one researcher sub-agent per sub-question. They run in parallel, search the
web and arXiv, and save cited notes to the shared notebook. Returns each researcher's
summary, note ids and gaps. Pass all questions in one call. A later call can fill
specific gaps. Budget: {MAX_RESEARCHERS} researchers per run in total.
""")
async def spawn_researchers(args: SpawnInput, ctx: ToolContext) -> list[dict]:
    st = _state(ctx)
    qs = [q.strip() for q in args.sub_questions if q.strip()]
    remaining = st.max_researchers - st.researchers
    if not qs:
        raise ValueError("no sub-questions given")
    if remaining <= 0:
        raise ValueError("researcher budget exhausted; work with the notes you have")
    qs = qs[:remaining]
    names = [f"researcher-{st.researchers + i + 1}" for i in range(len(qs))]
    st.researchers += len(qs)
    sem = asyncio.Semaphore(min(MAX_PARALLEL, st.llm.max_parallel_agents))

    async def one(name: str, q: str) -> dict:
        async with sem:
            before = ctx.store.count_notes(ctx.run_id, agent=name)
            try:
                res = await run_researcher(st.llm, ctx.store, ctx.bus, ctx.run_id, st.topic,
                                           q, name=name, **st.researcher_kw)
            except ProviderExhausted:
                raise
            except Exception as e:  # one failed researcher shouldn't sink the run
                await ctx.bus.emit(ctx.run_id, name, "error", message=str(e))
                return {"researcher": name, "sub_question": q, "status": "error",
                        "error": str(e)}
            out = res.output if isinstance(res.output, dict) else {}
            return {"researcher": name, "sub_question": q, "status": res.status,
                    "notes_saved": ctx.store.count_notes(ctx.run_id, agent=name) - before,
                    "summary": out.get("summary", res.text[-800:]),
                    "note_ids": out.get("note_ids", []), "gaps": out.get("gaps", [])}

    await ctx.bus.emit(ctx.run_id, ctx.agent, "spawn", researchers=names, sub_questions=qs)
    results = await asyncio.gather(*(one(n, q) for n, q in zip(names, qs)))
    return list(results)


# ── delegate writing ─────────────────────────────────────────────────────────
class DraftInput(BaseModel):
    guidance: str = Field(description=(
        "Instructions for the slide writer. For the first draft: the story arc, emphasis, "
        "and what this audience cares about. For revisions: the specific fixes to make "
        "(paste the critic's issues and add your own priorities)."))


@tool(description="""
Have the slide-writer sub-agent draft the deck outline from the notebook, or revise its
previous draft if one exists. The writer only cites saved notes, and every draft is
checked automatically for grounding and layout. Returns the slide list and any
remaining automated issues. Call build_deck afterwards to render it.
""")
async def draft_outline(args: DraftInput, ctx: ToolContext) -> dict:
    st = _state(ctx)
    if st.writer is None:
        st.writer = WriterSession(st.llm, ctx.store, ctx.bus, ctx.run_id, st.topic,
                                  st.audience, st.n_slides, **st.writer_kw)
        res = await st.writer.draft(args.guidance)
    else:
        res = await st.writer.revise(args.guidance)
    ctx.extras["outline"] = res.outline
    return {"slides": [f"{i}. [{s.layout}] {s.title}" for i, s in enumerate(res.outline.slides, 1)],
            "remaining_issues": [str(i) for i in res.issues], "attempts": res.attempts,
            "cited_notes": len(res.outline.all_note_refs())}


# ── critique ─────────────────────────────────────────────────────────────────
class ReviewInput(BaseModel):
    focus: str | None = Field(description="Optional: something specific the critic should check")


@tool(description=f"""
Send the most recently built deck to the critic sub-agent. It checks every claim
against its cited evidence, looks at rendered images of each slide, and returns a
score (1-10), a verdict (pass/revise) and specific fixes. At most {MAX_REVIEWS} reviews
per run: if the verdict is revise, call draft_outline with the fixes, build_deck, then
review again.
""")
async def review_deck(args: ReviewInput, ctx: ToolContext) -> dict:
    st = _state(ctx)
    if len(st.critiques) >= st.max_reviews:
        raise ValueError(f"review limit ({st.max_reviews}) reached; call finish")
    outline: Outline | None = ctx.extras.get("outline")
    deck = ctx.store.latest_deck(ctx.run_id)
    if outline is None or deck is None or deck["outline_json"] != outline.model_dump_json():
        raise ValueError("the latest outline hasn't been rendered; call build_deck first")
    res = await run_critic(st.llm, ctx.store, ctx.bus, ctx.run_id, outline, deck["path"],
                           focus=args.focus, **st.critic_kw)
    st.critiques.append(res.critique)
    return {**res.critique.model_dump(),
            "feedback_for_writer": res.critique.as_feedback(),
            "reviews_remaining": st.max_reviews - len(st.critiques)}


# ── finish (terminal) ────────────────────────────────────────────────────────
class FinishInput(BaseModel):
    summary: str = Field(description="2-4 sentences for the user: what the deck covers, "
                                     "its quality, and any known gaps")


@tool(terminal=True, description="""
Finish the run and report to the user. Call this once a deck has been built and either
passed review or used up its review budget. If research produced no notes and the
researcher budget is exhausted, call this right away and explain what failed.
""")
async def finish(args: FinishInput, ctx: ToolContext) -> dict:
    st = _state(ctx)
    deck = ctx.store.latest_deck(ctx.run_id)
    if deck is None and ctx.store.count_notes(ctx.run_id) > 0:
        raise ValueError("no deck built yet; call draft_outline and build_deck first")
    # With no notes at all there's nothing to build; allow an honest failure report.
    last = st.critiques[-1] if st.critiques else None
    return {"summary": args.summary, "deck_path": deck["path"] if deck else None,
            "score": last.score if last else None, "verdict": last.verdict if last else None,
            "reviews": len(st.critiques), "researchers": st.researchers}
