"""End-to-end multi-agent run against a scripted router client (offline)."""

import asyncio
from types import SimpleNamespace as NS
import json

import pytest

from decksmith.agent.critic import Critique, CritiqueIssue, critic_content
from decksmith.agent.orchestrator import run_orchestrator
from decksmith.deck.schema import Bullet, Outline, SlideSpec
from decksmith.events import EventBus
from decksmith.store import Store
from decksmith.tools import orchestration
from decksmith.tools.registry import ToolContext
from tests.fakes import RouterClient, message, text, tool_use


def route(req) -> str:
    sys = req["system"][0]["text"]
    first = req["messages"][0]["content"]
    if sys.startswith("You are a research agent"):
        return "researcher:" + first.split("Your sub-question: ")[1]
    if sys.startswith("You are the slide writer"):
        return "writer"
    if sys.startswith("You are a demanding reviewer"):
        return "critic"
    if sys.startswith("You are the lead editor"):
        return "orchestrator"
    raise AssertionError("unroutable request")


def note_input(q):
    return {"claim": f"Finding about {q} with a number 42%.",
            "evidence_quote": f"our analysis of {q} found a 42% change",
            "source_url": f"https://example.org/{q.lower()}", "source_title": f"Source {q}"}


def researcher_script(q):
    def submit(req):
        # read the note id returned by save_note in the previous turn
        result = req["messages"][-1]["content"][0]
        nid = json.loads(result["content"])["note_id"]
        return message(tool_use(f"{q}-2", "submit_findings",
                                {"summary": f"{q} answered [{nid}]", "note_ids": [nid],
                                 "gaps": []}), stop_reason="tool_use")
    return [message(tool_use(f"{q}-1", "save_note", note_input(q)), stop_reason="tool_use"),
            submit]


def outline(title_suffix=""):
    def S(layout, title, bullets=(), subtitle=None):
        return SlideSpec(layout=layout, title=title, subtitle=subtitle, bullets=list(bullets),
                         left_heading=None, right_heading=None, right_bullets=[], chart=None,
                         quote=None, speaker_notes="notes")
    return Outline(deck_title="Test deck" + title_suffix, subtitle="sub", audience="testers",
                   slides=[S("title", "Test deck" + title_suffix, subtitle="sub"),
                           S("bullets", "Q1 moved 42%", [Bullet(text="Q1 changed 42%", note_ids=["n1"])]),
                           S("conclusion", "Takeaways", [Bullet(text="Q2 also moved", note_ids=["n2"])])])


def critique(score, issues):
    return Critique(score=score, verdict="pass", strengths=["clear"], issues=issues).model_dump_json()


HIGH = CritiqueIssue(slide=2, type="unsupported_claim", severity="high",
                     problem="overstates", fix="soften the claim on slide 2")


def orch(id, name, inp):
    return message(tool_use(id, name, inp), stop_reason="tool_use")


@pytest.fixture
def scripted(monkeypatch, tmp_path):
    import decksmith.tools.deck as deck_mod
    monkeypatch.setattr(deck_mod, "DATA_DIR", tmp_path)
    scripts = {
        "orchestrator": [
            orch("o1", "create_research_plan", {"sub_questions": ["Q1", "Q2"], "rationale": "r"}),
            orch("o2", "spawn_researchers", {"sub_questions": ["Q1", "Q2"]}),
            orch("o3", "draft_outline", {"guidance": "lead with the 42% figure"}),
            orch("o4", "build_deck", {"theme": "paper"}),
            orch("o5", "review_deck", {"focus": None}),
            orch("o6", "draft_outline", {"guidance": "apply critic fix: soften the claim on slide 2"}),
            orch("o7", "build_deck", {"theme": "paper"}),
            orch("o8", "review_deck", {"focus": "slide 2"}),
            orch("o9", "finish", {"summary": "Done."}),
        ],
        "researcher:Q1": researcher_script("Q1"),
        "researcher:Q2": researcher_script("Q2"),
        "writer": [message(text(outline().model_dump_json()), stop_reason="end_turn"),
                   message(text(outline(" v2").model_dump_json()), stop_reason="end_turn")],
        "critic": [message(text(critique(9, [HIGH])), stop_reason="end_turn"),  # high → forced revise
                   message(text(critique(9, [])), stop_reason="end_turn")],
    }
    client = RouterClient(route, scripts)
    store = Store()
    run_id = store.create_run("t")
    bus = EventBus()
    res = asyncio.run(run_orchestrator(client, store, bus, run_id, "test topic", "testers", 3,
                                       "paper"))
    return client, store, run_id, bus, res, tmp_path


def test_full_run_finishes_with_passing_review(scripted):
    client, store, run_id, _, res, tmp_path = scripted
    assert res.agent.status == "finished"
    out = res.agent.output
    assert out["verdict"] == "pass" and out["score"] == 9 and out["reviews"] == 2
    assert out["researchers"] == 2
    assert (tmp_path / run_id / "deck.pptx").exists()
    assert (tmp_path / run_id / "deck-v1.pptx").exists() and (tmp_path / run_id / "deck-v2.pptx").exists()
    assert out["deck_path"].endswith("deck-v2.pptx")
    assert all(not v for v in client.scripts.values())       # every scripted turn consumed


def test_researchers_ran_in_parallel(scripted):
    client, store, run_id, bus, res, _ = scripted
    assert client.peak["researcher"] == 2
    spawn_result = client.calls("orchestrator")[2]["messages"][-1]["content"][0]
    results = json.loads(spawn_result["content"])
    assert {r["researcher"] for r in results} == {"researcher-1", "researcher-2"}
    assert all(r["notes_saved"] == 1 and r["status"] == "finished" for r in results)
    assert store.count_notes(run_id) == 2


def test_critic_forced_revise_and_writer_got_feedback(scripted):
    client, *_ = scripted
    first_review = json.loads(client.calls("orchestrator")[5]["messages"][-1]["content"][0]["content"])
    assert first_review["verdict"] == "revise"          # score 9 but a high-severity issue
    assert "soften the claim" in first_review["feedback_for_writer"]
    writer_calls = client.calls("writer")
    assert len(writer_calls) == 2
    assert "soften the claim on slide 2" in writer_calls[1]["messages"][-1]["content"]
    # the revision continues the same conversation (prompt, draft, feedback)
    assert len(writer_calls[1]["messages"]) == 3


def test_critic_sees_evidence_and_slide_images(scripted):
    client, *_ = scripted
    content = client.calls("critic")[0]["messages"][0]["content"]
    images = [c for c in content if c["type"] == "image"]
    assert len(images) == 4                              # 3 slides + sources slide
    assert "evidence:" in content[0]["text"] and "42% change" in content[0]["text"]
    assert client.calls("critic")[0]["output_config"]["format"]["type"] == "json_schema"


def test_orchestrator_context_stays_small(scripted):
    """The writer's outline JSON never enters the orchestrator's context."""
    client, *_ = scripted
    last = client.calls("orchestrator")[-1]["messages"]
    blob = json.dumps([m["content"] for m in last if m["role"] == "user"], default=str)
    assert "speaker_notes" not in blob


def test_review_requires_fresh_build_and_respects_budget():
    store = Store()
    run_id = store.create_run("t")
    st = orchestration.RunState(llm=NS(max_parallel_agents=5), topic="t", audience="a", n_slides=3, theme="paper")
    ctx = ToolContext(run_id=run_id, agent="o", store=store, bus=EventBus(),
                      extras={"state": st, "outline": outline()})
    inp = orchestration.review_deck.input_model(focus=None)
    with pytest.raises(ValueError, match="build_deck first"):
        asyncio.run(orchestration.review_deck(inp, ctx))
    st.critiques = [None, None]
    with pytest.raises(ValueError, match="review limit"):
        asyncio.run(orchestration.review_deck(inp, ctx))


def test_spawn_budget_is_enforced(monkeypatch):
    calls = []

    async def fake_researcher(client, store, bus, run_id, topic, q, name, **kw):
        calls.append(name)
        from decksmith.agent.loop import AgentResult
        return AgentResult(status="finished", output={"summary": "s", "note_ids": [], "gaps": []})

    monkeypatch.setattr(orchestration, "run_researcher", fake_researcher)
    store = Store()
    run_id = store.create_run("t")
    st = orchestration.RunState(llm=NS(max_parallel_agents=5), topic="t", audience="a", n_slides=3, theme="paper")
    ctx = ToolContext(run_id=run_id, agent="o", store=store, bus=EventBus(), extras={"state": st})
    spawn = orchestration.spawn_researchers
    asyncio.run(spawn(spawn.input_model(sub_questions=[f"q{i}" for i in range(6)]), ctx))
    out = asyncio.run(spawn(spawn.input_model(sub_questions=[f"r{i}" for i in range(6)]), ctx))
    assert len(out) == 2 and len(calls) == orchestration.MAX_RESEARCHERS
    with pytest.raises(ValueError, match="budget exhausted"):
        asyncio.run(spawn(spawn.input_model(sub_questions=["x"]), ctx))


def test_critique_normalization():
    c = Critique(score=12, verdict="pass", strengths=[], issues=[HIGH]).normalized()
    assert c.score == 10 and c.verdict == "revise"
    assert Critique(score=7, verdict="pass", strengths=[], issues=[]).normalized().verdict == "revise"
    assert Critique(score=8, verdict="revise", strengths=[], issues=[]).normalized().verdict == "pass"


def test_lite_budget_limits_research_and_reviews(monkeypatch):
    from decksmith.agent import orchestrator as orch_mod
    captured = {}

    class StopLoop(Exception):
        pass

    async def fake_run(self, prompt):
        captured["prompt"] = prompt
        captured["steps"] = self.cfg.max_steps
        captured["state"] = self.ctx.extras["state"]
        raise StopLoop

    monkeypatch.setattr(orch_mod.AgentLoop, "run", fake_run)
    store = Store()
    with pytest.raises(StopLoop):
        asyncio.run(orch_mod.run_orchestrator(RouterClient(route, {}), store, EventBus(),
                                              store.create_run("t"), "t", "a", 5, budget="lite"))
    st = captured["state"]
    assert st.max_researchers == 2 and st.max_reviews == 1
    assert st.researcher_kw["max_steps"] == 14 and captured["steps"] == 14
    assert "at most 2 researchers" in captured["prompt"]


def test_finish_without_deck_only_when_research_found_nothing():
    store = Store()
    run_id = store.create_run("t")
    st = orchestration.RunState(llm=NS(max_parallel_agents=5), topic="t", audience="a",
                                n_slides=3, theme="paper")
    ctx = ToolContext(run_id=run_id, agent="o", store=store, bus=EventBus(), extras={"state": st})
    fin = orchestration.finish
    out = asyncio.run(fin(fin.input_model(summary="research failed"), ctx))
    assert out["deck_path"] is None
    store.add_note(run_id, "r", "q", "c", "a long enough quote", "https://x.org", "X")
    with pytest.raises(ValueError, match="no deck built"):
        asyncio.run(fin(fin.input_model(summary="s"), ctx))
