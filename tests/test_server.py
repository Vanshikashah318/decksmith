"""Web API end-to-end, offline: start a run, stream SSE, fetch slides + deck."""

import json

import pytest
from fastapi.testclient import TestClient

from decksmith import server as server_mod
from decksmith.providers import as_provider
from decksmith.store import Store
from tests import test_orchestrator as T
from tests.fakes import RouterClient, message, text


def scripted_client():
    o = T.orch
    return RouterClient(T.route, {
        "orchestrator": [
            o("o1", "create_research_plan", {"sub_questions": ["Q1", "Q2"], "rationale": "r"}),
            o("o2", "spawn_researchers", {"sub_questions": ["Q1", "Q2"]}),
            o("o3", "draft_outline", {"guidance": "g"}),
            o("o4", "build_deck", {"theme": "paper"}),
            o("o5", "review_deck", {"focus": None}),
            o("o6", "finish", {"summary": "All good."}),
        ],
        "researcher:Q1": T.researcher_script("Q1"),
        "researcher:Q2": T.researcher_script("Q2"),
        "writer": [message(text(T.outline().model_dump_json()), stop_reason="end_turn")],
        "critic": [message(text(T.critique(9, [])), stop_reason="end_turn")],
    })


@pytest.fixture
def client(monkeypatch, tmp_path):
    import decksmith.tools.deck as deck_mod
    monkeypatch.setattr(deck_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_mod, "get_provider", lambda name=None: as_provider(scripted_client()))
    app = server_mod.create_app(Store(tmp_path / "t.db"))
    with TestClient(app) as c:
        yield c


def read_events(c, run_id):
    events = []
    with c.stream("GET", f"/api/runs/{run_id}/events") as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                events.append(ev)
                if ev["type"] == "run_finished":
                    break
    return events


def test_index_and_config(client):
    assert "DeckSmith" in client.get("/").text
    cfg = client.get("/api/config").json()
    assert {p["name"] for p in cfg["providers"]} == {"anthropic", "gemini", "openrouter"}
    assert "midnight" in cfg["themes"] and "lite" in cfg["budgets"]


def test_full_run_over_http(client):
    r = client.post("/api/runs", json={"topic": "test topic", "audience": "testers",
                                       "slides": 3, "theme": "paper", "budget": "lite"})
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    events = read_events(client, run_id)
    types = [e["type"] for e in events]
    for t in ("run_started", "plan", "spawn", "note", "outline", "deck", "slides", "critique",
              "run_finished"):
        assert t in types, t
    final = events[-1]["data"]
    assert final["status"] == "done" and final["result"]["score"] == 9
    assert len(final["slides"]) == 4                       # 3 slides + sources

    info = client.get(f"/api/runs/{run_id}").json()
    assert info["status"] == "done" and info["deck_url"] and info["notes"] == 2

    img = client.get(info["slides"][0])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    deck = client.get(info["deck_url"])
    assert deck.status_code == 200 and deck.content[:2] == b"PK"          # pptx is a zip
    assert "test-topic.pptx" in deck.headers["content-disposition"]

    # replaying the stream after completion returns the full history and ends
    assert [e["type"] for e in read_events(client, run_id)] == types
    hist = client.get("/api/runs").json()
    assert hist[0]["id"] == run_id and hist[0]["has_deck"]


def test_events_are_trimmed_for_the_browser(client):
    run_id = client.post("/api/runs", json={"topic": "trim test", "slides": 3}).json()["run_id"]
    for ev in read_events(client, run_id):
        assert len(json.dumps(ev)) < 20_000


def test_bad_input_and_unknown_ids(client):
    assert client.post("/api/runs", json={"topic": "x"}).status_code == 422          # too short
    assert client.post("/api/runs", json={"topic": "valid topic", "theme": "neon"}).status_code == 400
    assert client.get("/api/runs/../../etc").status_code == 404
    assert client.get("/api/runs/deadbeef00").status_code == 404
    assert client.get("/api/runs/deadbeef00/deck").status_code == 404


def test_missing_key_is_reported(monkeypatch, tmp_path):
    def no_key(name=None):
        raise RuntimeError("set GEMINI_API_KEY")
    monkeypatch.setattr(server_mod, "get_provider", no_key)
    with TestClient(server_mod.create_app(Store(tmp_path / "t.db"))) as c:
        r = c.post("/api/runs", json={"topic": "valid topic"})
        assert r.status_code == 400 and "GEMINI_API_KEY" in r.json()["detail"]
