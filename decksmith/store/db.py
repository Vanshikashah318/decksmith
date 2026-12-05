"""SQLite persistence: runs, research notes, and a full tool-call trace."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..models import Note

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, topic TEXT NOT NULL, status TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
    sub_question TEXT NOT NULL, claim TEXT NOT NULL, evidence_quote TEXT NOT NULL,
    source_url TEXT NOT NULL, source_title TEXT NOT NULL, agent TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE (run_id, claim, source_url)
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, agent TEXT NOT NULL,
    tool TEXT NOT NULL, input_json TEXT NOT NULL, output_json TEXT NOT NULL,
    is_error INTEGER NOT NULL, duration_ms INTEGER NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS decks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, outline_json TEXT NOT NULL,
    path TEXT, theme TEXT, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, agent TEXT NOT NULL,
    model TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
    cache_read INTEGER, cache_write INTEGER, cost_usd REAL, created_at REAL NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    # ── runs ────────────────────────────────────────────────────────────────
    def create_run(self, topic: str) -> str:
        run_id = uuid.uuid4().hex[:10]
        with self._lock, self._db:
            self._db.execute("INSERT INTO runs VALUES (?,?,?,?)",
                             (run_id, topic, "running", time.time()))
        return run_id

    def set_run_status(self, run_id: str, status: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, topic, status, created_at FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    # ── decks ───────────────────────────────────────────────────────────────
    def save_deck(self, run_id: str, outline_json: str, path: str | None,
                  theme: str | None) -> int:
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO decks (run_id, outline_json, path, theme, created_at)"
                " VALUES (?,?,?,?,?)", (run_id, outline_json, path, theme, time.time()))
        return int(cur.lastrowid)

    def latest_deck(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM decks WHERE run_id=? ORDER BY id DESC LIMIT 1",
                                   (run_id,)).fetchone()
        return dict(row) if row else None

    # ── notes ───────────────────────────────────────────────────────────────
    def add_note(self, run_id: str, agent: str, sub_question: str, claim: str,
                 evidence_quote: str, source_url: str, source_title: str) -> tuple[int, bool]:
        """Insert a note; returns (note_id, created). Duplicates return the existing id."""
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO notes (run_id, sub_question, claim, evidence_quote,"
                " source_url, source_title, agent, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, sub_question, claim, evidence_quote, source_url, source_title,
                 agent, time.time()),
            )
            if cur.rowcount:
                return int(cur.lastrowid), True
            row = self._db.execute(
                "SELECT id FROM notes WHERE run_id=? AND claim=? AND source_url=?",
                (run_id, claim, source_url)).fetchone()
            return int(row["id"]), False

    def query_notes(self, run_id: str, keyword: str | None = None,
                    sub_question: str | None = None, limit: int = 50) -> list[Note]:
        sql, args = "SELECT * FROM notes WHERE run_id=?", [run_id]
        if keyword:
            sql += " AND (claim LIKE ? OR evidence_quote LIKE ? OR source_title LIKE ?)"
            args += [f"%{keyword}%"] * 3
        if sub_question:
            sql += " AND sub_question LIKE ?"
            args.append(f"%{sub_question}%")
        sql += " ORDER BY id LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [Note(**{k: r[k] for k in Note.model_fields}) for r in rows]

    def count_notes(self, run_id: str, agent: str | None = None) -> int:
        sql, args = "SELECT COUNT(*) FROM notes WHERE run_id=?", [run_id]
        if agent:
            sql += " AND agent=?"
            args.append(agent)
        with self._lock:
            return int(self._db.execute(sql, args).fetchone()[0])

    def usage_by_agent(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT agent, model, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens,"
                " SUM(output_tokens) AS output_tokens, SUM(cache_read) AS cache_read,"
                " SUM(cost_usd) AS cost_usd FROM usage WHERE run_id=?"
                " GROUP BY agent, model ORDER BY MIN(id)", (run_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_notes(self, run_id: str, ids: list[int]) -> list[Note]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM notes WHERE run_id=? AND id IN ({q})", [run_id, *ids]).fetchall()
        return [Note(**{k: r[k] for k in Note.model_fields}) for r in rows]

    # ── trace ───────────────────────────────────────────────────────────────
    def log_tool_call(self, run_id: str, agent: str, tool: str, input: Any, output: Any,
                      is_error: bool, duration_ms: int) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO tool_calls (run_id, agent, tool, input_json, output_json,"
                " is_error, duration_ms, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, agent, tool, json.dumps(input, default=str),
                 json.dumps(output, default=str), int(is_error), duration_ms, time.time()),
            )

    def tool_calls(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM tool_calls WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
        return [dict(r) for r in rows]

    def log_usage(self, run_id: str, agent: str, model: str, input_tokens: int,
                  output_tokens: int, cache_read: int, cache_write: int, cost: float) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO usage (run_id, agent, model, input_tokens, output_tokens,"
                " cache_read, cache_write, cost_usd, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, agent, model, input_tokens, output_tokens, cache_read,
                 cache_write, cost, time.time()),
            )
