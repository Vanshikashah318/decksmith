"""Orchestrator: the lead agent that plans, fans out, delegates and iterates.

    orchestrator (Opus 5.5 / Gemini)
      ├─ create_research_plan
      ├─ spawn_researchers ──▶ researcher-1 … researcher-N (Sonnet 5.5, in parallel)
      ├─ query_notes
      ├─ draft_outline ──────▶ writer session (Opus 5.5, structured output + validator)
      ├─ build_deck ─────────▶ renderer
      ├─ review_deck ────────▶ critic (Sonnet 5.5, multimodal, structured output)
      └─ finish
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from ..events import EventBus
from ..providers import Provider, as_provider
from ..render import THEMES
from ..store import Store
from ..tools.deck import build_deck
from ..tools.orchestration import (RunState, create_research_plan, draft_outline, finish,
                                   review_deck, spawn_researchers)
from ..tools.registry import ToolContext
from ..tools.research import query_notes
from .loop import AgentConfig, AgentLoop, AgentResult

SYSTEM = files("decksmith.agent").joinpath("prompts/orchestrator.md").read_text()
AGENT = "orchestrator"
ORCHESTRATOR_TOOLS = [create_research_plan, spawn_researchers, query_notes, draft_outline,
                      build_deck, review_deck, finish]


# Budgets. "lite" keeps a run to roughly 30-45 model requests (fits tight free
# tiers); "full" is the default.
BUDGETS: dict[str, dict[str, Any]] = {
    "full": {"max_researchers": 8, "max_reviews": 2, "researcher_steps": 25,
             "orchestrator_steps": 30},
    "lite": {"max_researchers": 2, "max_reviews": 1, "researcher_steps": 14,
             "orchestrator_steps": 14},
}


@dataclass
class OrchestratorResult:
    agent: AgentResult
    state: RunState


def orchestrator_config(model: str, effort: str = "high", max_steps: int = 30) -> AgentConfig:
    return AgentConfig(name=AGENT, model=model, system=SYSTEM, tools=ORCHESTRATOR_TOOLS,
                       effort=effort, max_steps=max_steps, require_terminal=True)


def task_prompt(topic: str, audience: str, n_slides: int, theme: str,
                budget: dict[str, Any] | None = None) -> str:
    b = budget or BUDGETS["full"]
    return (f"Make a deck.\n\nTopic: {topic}\nAudience: {audience}\n"
            f"Length: about {n_slides} slides (plus an automatic sources slide)\n"
            f"Theme: {theme} (available: {', '.join(THEMES)})\n"
            f"Budget for this run: at most {b['max_researchers']} researchers in total and "
            f"{b['max_reviews']} critic review(s). Plan your sub-questions to fit.")


async def run_orchestrator(llm: Provider | Any, store: Store, bus: EventBus,
                           run_id: str, topic: str, audience: str, n_slides: int,
                           theme: str = "midnight", *, model: str | None = None,
                           researcher_kw: dict[str, Any] | None = None,
                           writer_kw: dict[str, Any] | None = None,
                           critic_kw: dict[str, Any] | None = None,
                           budget: str = "full") -> OrchestratorResult:
    llm = as_provider(llm)
    b = BUDGETS[budget]
    state = RunState(llm=llm, topic=topic, audience=audience, n_slides=n_slides,
                     theme=theme,
                     researcher_kw={"max_steps": b["researcher_steps"], **(researcher_kw or {})},
                     writer_kw=writer_kw or {}, critic_kw=critic_kw or {},
                     max_researchers=b["max_researchers"], max_reviews=b["max_reviews"])
    ctx = ToolContext(run_id=run_id, agent=AGENT, store=store, bus=bus,
                      extras={"state": state, "n_slides": n_slides})
    cfg = orchestrator_config(model=model or llm.models.orchestrator,
                              max_steps=b["orchestrator_steps"])
    loop = AgentLoop(llm, cfg, ctx)
    result = await loop.run(task_prompt(topic, audience, n_slides, theme, b))
    return OrchestratorResult(agent=result, state=state)
