"""Researcher subagent: answers one sub-question and hands back cited notes.

On Claude it uses Anthropic's hosted web_search/web_fetch. On other providers it
gets client-side tools with the same names (DuckDuckGo + our own fetcher).
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

from ..config import WEB_FETCH_TOOL, WEB_SEARCH_TOOL
from ..events import EventBus
from ..providers import Provider, as_provider
from ..store import Store
from ..tools.registry import ToolContext
from ..tools.research import RESEARCH_TOOLS
from ..tools.web import CLIENT_WEB_TOOLS
from .loop import AgentConfig, AgentLoop, AgentResult

SYSTEM = files("decksmith.agent").joinpath("prompts/researcher.md").read_text()
WRAP_UP = ("[budget] {left} turn(s) left. Stop searching. Now save_note every useful fact from "
           "pages you've already read (several save_note calls at once), then call "
           "submit_findings. Unsaved findings are lost.")


def researcher_config(llm: Provider, name: str = "researcher", model: str | None = None,
                      effort: str = "medium", max_steps: int = 25) -> AgentConfig:
    if llm.supports_server_web:
        tools, server = RESEARCH_TOOLS, [WEB_SEARCH_TOOL, WEB_FETCH_TOOL]
    else:
        tools, server = [*CLIENT_WEB_TOOLS, *RESEARCH_TOOLS], []
    return AgentConfig(name=name, model=model or llm.models.worker, system=SYSTEM,
                       tools=tools, server_tools=server, effort=effort, max_steps=max_steps,
                       require_terminal=True, wrap_up_at=3, wrap_up_message=WRAP_UP)


async def run_researcher(llm: Provider | Any, store: Store, bus: EventBus,
                         run_id: str, topic: str, sub_question: str,
                         name: str = "researcher", **cfg_kw) -> AgentResult:
    llm = as_provider(llm)
    ctx = ToolContext(run_id=run_id, agent=name, store=store, bus=bus,
                      extras={"sub_question": sub_question})
    loop = AgentLoop(llm, researcher_config(llm, name=name, **cfg_kw), ctx)
    prompt = (f"Overall deck topic: {topic}\n\n"
              f"Your sub-question: {sub_question}")
    return await loop.run(prompt)
