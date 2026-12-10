"""Indexer: one `docs` table (metadata + text), an FTS5 index (BM25) and a ChromaDB collection (vectors), linked by doc_id."""
from __future__ import annotations

import json
import re

import chromadb

from . import config
from .db import to_ts, write_tx

COLLECTION = "docs"


def chunk_kb(article: dict, max_words: int = 500) -> list[dict]:
    """Split at heading boundaries; merge small sections up to ~500 words."""
    sections = re.split(r"\n(?=#{1,3} )", article["body"])
    chunks, cur = [], []
    for s in sections:
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
            chunks.append("\n".join(cur))
            cur = []
        cur.append(s)
    if cur:
        chunks.append("\n".join(cur))
    return [{"chunk_no": i + 1, "text": c, "single": len(chunks) == 1} for i, c in enumerate(chunks)]


def ticket_doc(t: dict) -> dict:
    codes = t.get("error_codes") or ""
    if codes.startswith("["):
        codes = " ".join(json.loads(codes))
    resolved = t["status"] == "resolved" and t.get("resolution_notes")
    search = " ".join(filter(None, [t["title"], t.get("symptoms") or "", codes, t.get("affected_service") or "",
                                    t.get("application") or "", t["resolution_notes"] if resolved else ""]))
    body = f"Problem: {t['title']}. {t.get('symptoms') or ''}".strip()
    if resolved:
        body += f"\nResolution: {t['resolution_notes']}"
    return dict(doc_id=t["id"], kind="ticket", ref_id=t["id"], title=t["title"], body=body, search_text=search,
                application=t.get("application") or "", affected_service=t.get("affected_service") or "",
                category=t.get("category") or "", status=t["status"], assignment_group=t.get("assignment_group") or "",
                environment=t.get("environment") or "", created_ts=to_ts(t["created_at"]),
                access_level=int(t.get("access_level") or 1), cluster_id=t.get("cluster_id") or "")


def kb_docs(a: dict) -> list[dict]:
    out = []
    for ch in chunk_kb(a):
        did = a["id"] if ch["single"] else f"{a['id']}.{ch['chunk_no']}"
        out.append(dict(doc_id=did, kind="kb", ref_id=did, title=a["title"], body=ch["text"], search_text=f"{a['title']} {ch['text']}",
                        application=a.get("application") or "", affected_service="", category=a.get("category") or "",
                        status="approved", assignment_group=a.get("owner") or "", environment="",
                        created_ts=to_ts(a.get("updated_at")), access_level=int(a.get("access_level") or 1),
                        cluster_id=a.get("cluster_id") or ""))
    return out


class Indexer:
    def __init__(self, con, embedder, chroma_path=None):
        self.con, self.embedder = con, embedder
        self.client = chromadb.PersistentClient(path=str(chroma_path or config.path("chroma")))
        self.col = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # --- writes -----------------------------------------------------------------
    def upsert(self, docs: list[dict]) -> None:
        if not docs:
            return
        for i in range(0, len(docs), 256):
            batch = docs[i:i + 256]
            vecs = self.embedder.encode([d["search_text"] for d in batch])  # slow: done before taking the SQLite write lock
            with write_tx(self.con):  # short, rolled back on error so no transaction is left open on this thread
                for d in batch:
                    old = self.con.execute("SELECT rowid FROM docs WHERE doc_id=?", (d["doc_id"],)).fetchone()
                    if old:
                        self.con.execute("DELETE FROM docs_fts WHERE rowid=?", (old[0],))
                        self.con.execute("DELETE FROM docs WHERE doc_id=?", (d["doc_id"],))
                    cur = self.con.execute(f"INSERT INTO docs ({','.join(d)}) VALUES ({','.join('?' * len(d))})", list(d.values()))
                    self.con.execute("INSERT INTO docs_fts(rowid, search_text) VALUES (?,?)", (cur.lastrowid, d["search_text"]))
            meta_keys = ("kind", "ref_id", "application", "category", "status", "assignment_group", "environment", "created_ts", "access_level")
            self.col.upsert(ids=[d["doc_id"] for d in batch], embeddings=vecs.tolist(),
                            metadatas=[{k: d[k] for k in meta_keys} for d in batch])

    def reset(self) -> None:
        with write_tx(self.con):
            self.con.execute("DELETE FROM docs")
            self.con.execute("DELETE FROM docs_fts")
        self.client.delete_collection(COLLECTION)
        self.col = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def rebuild(self, ticket_splits=("train", "open")) -> dict:
        """Rebuild both indexes from SQLite (the vector store is always reproducible from it)."""
        self.reset()
        q = f"SELECT * FROM tickets WHERE split IN ({','.join('?' * len(ticket_splits))}) OR split IS NULL"
        tickets = [dict(r) for r in self.con.execute(q, ticket_splits)]
        self.upsert([ticket_doc(t) for t in tickets])
        kb = [dict(r) for r in self.con.execute("SELECT * FROM kb_articles WHERE approved=1")]  # drafts are never indexed
        self.upsert([d for a in kb for d in kb_docs(a)])
        return {"tickets": len(tickets), "kb_articles": len(kb), "docs": self.con.execute("SELECT COUNT(*) FROM docs").fetchone()[0]}

    def index_ticket(self, ticket_id: str) -> None:
        """Called when a ticket is created or closed so it becomes searchable evidence."""
        row = self.con.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if row:
            self.upsert([ticket_doc(dict(row))])
