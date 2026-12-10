"""SQLite: source of truth for tickets, KB, audit runs, feedback, plus the FTS5 keyword index."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config
from .taxonomy import taxonomy

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
  id TEXT PRIMARY KEY, title TEXT, description TEXT, symptoms TEXT, error_codes TEXT,
  application TEXT, affected_service TEXT, environment TEXT,
  category TEXT, subcategory TEXT, priority TEXT, intent TEXT, status TEXT,
  assignment_group TEXT, access_level INTEGER DEFAULT 1, resolution_notes TEXT,
  created_at TEXT, recommended_at TEXT, resolved_at TEXT,
  handled_with_assistant INTEGER DEFAULT 0, is_synthetic INTEGER DEFAULT 0,
  cluster_id TEXT, split TEXT);
CREATE TABLE IF NOT EXISTS kb_articles (
  id TEXT PRIMARY KEY, title TEXT, body TEXT, application TEXT, category TEXT,
  approved INTEGER, owner TEXT, updated_at TEXT, access_level INTEGER DEFAULT 1,
  cluster_id TEXT, is_synthetic INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS analysis_runs (
  id TEXT PRIMARY KEY, ticket_id TEXT, analyst TEXT, input_hash TEXT, masked_input TEXT,
  predictions TEXT, evidence TEXT, recommendation TEXT, confidence_band TEXT,
  gate_detail TEXT, duplicates TEXT, escalation TEXT,
  llm_model TEXT, routing_reason TEXT, tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL,
  prompt_version TEXT, prompt TEXT, model_version TEXT, latency_ms INTEGER,
  recommended_at TEXT, reviewer_decision TEXT);
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY, run_id TEXT, target_type TEXT, target_id TEXT, verdict TEXT,
  comment TEXT, reviewer TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS taxonomy (category TEXT, subcategory TEXT, intent TEXT, priority TEXT, definition TEXT);
-- Retrieval documents (ticket records and KB chunks) with filter metadata; FTS5 gives BM25.
CREATE TABLE IF NOT EXISTS docs (
  doc_id TEXT PRIMARY KEY, kind TEXT, ref_id TEXT, title TEXT, body TEXT, search_text TEXT,
  application TEXT, affected_service TEXT, category TEXT, status TEXT, assignment_group TEXT,
  environment TEXT, created_ts INTEGER, access_level INTEGER, cluster_id TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(search_text);
CREATE INDEX IF NOT EXISTS ix_tickets_status ON tickets(status);
CREATE INDEX IF NOT EXISTS ix_runs_ticket ON analysis_runs(ticket_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_ts(iso: str | None) -> int:
    if not iso:
        return 0
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def _open(path: str) -> sqlite3.Connection:
    # timeout = busy wait: a writer waits for another thread's write transaction instead of failing with "database is locked"
    con = sqlite3.connect(path, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


class ThreadLocalConnection:
    """Drop-in for sqlite3.Connection that opens one connection per thread.

    A sqlite3 connection (and its cursors and transaction) must not be used by two threads at once; FastAPI runs
    sync endpoints in a thread pool, so a single shared connection interleaves statements and transactions under load.
    WAL mode lets the per-thread connections read concurrently; writes are serialised by SQLite itself."""

    def __init__(self, path: str):
        self.path = path
        self._local = threading.local()

    @property
    def raw(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = self._local.con = _open(self.path)
        return con

    def __getattr__(self, name):  # execute, executescript, commit, rollback, in_transaction, ...
        return getattr(self.raw, name)

    def __enter__(self):
        return self.raw.__enter__()

    def __exit__(self, *exc):
        return self.raw.__exit__(*exc)


def connect(path=None) -> sqlite3.Connection | ThreadLocalConnection:
    p = str(path or config.path("db"))
    return _open(p) if p == ":memory:" else ThreadLocalConnection(p)  # :memory: is per-connection, so it cannot be split


@contextmanager
def write_tx(con):
    """BEGIN IMMEDIATE: take the write lock up front, so read-then-write sequences (e.g. next id) are atomic across threads."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise


def init_db(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    if not con.execute("SELECT 1 FROM taxonomy LIMIT 1").fetchone():
        t = taxonomy()
        for cat, subs in t["categories"].items():
            for s in subs:
                con.execute("INSERT INTO taxonomy VALUES (?,?,?,?,?)", (cat, s, None, None, None))
        for p, d in t["priorities"].items():
            con.execute("INSERT INTO taxonomy VALUES (?,?,?,?,?)", (None, None, None, p, d))
        for i in t["intents"]:
            con.execute("INSERT INTO taxonomy VALUES (?,?,?,?,?)", (None, None, i, None, None))
    con.commit()


@contextmanager
def tx(con: sqlite3.Connection):
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise


def rows(con, sql: str, args=()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, args).fetchall()]


def jdump(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=str)
