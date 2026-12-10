"""Hybrid retriever: BM25 (FTS5) + vector (Chroma) -> reciprocal rank fusion -> cross-encoder rerank."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .config import get_config
from .filters import Filters

STOP = set("a an the and or of to in on at is are was were be been it its this that these those for with from by as i my we our you your "
           "not no but have has had do does did can cannot could would should will just still also after before again when then than so "
           "me us they them he she there here what which who how please help team hi hello thanks regards".split())


@dataclass
class Hit:
    doc_id: str
    kind: str
    ref_id: str
    title: str
    excerpt: str
    application: str
    category: str
    status: str
    assignment_group: str
    affected_service: str
    cluster_id: str
    created_ts: int
    rrf: float = 0.0
    rerank: float = 0.0
    bm25_rank: int | None = None
    vec_rank: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def fts_query(text: str, max_tokens: int = 40) -> str:
    toks, seen = [], set()
    for t in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        if len(t) >= 2 and t not in STOP and t not in seen:
            seen.add(t)
            toks.append(t)
    return " OR ".join(f'"{t}"' for t in toks[:max_tokens])


class Retriever:
    def __init__(self, indexer, reranker):
        self.ix, self.con, self.reranker = indexer, indexer.con, reranker
        self.cfg = get_config()["retrieval"]

    def _bm25(self, query: str, f: Filters, k: int) -> list[str]:
        q = fts_query(query)
        if not q:
            return []
        clause, params = f.to_sql()
        sql = (f"SELECT d.doc_id FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid "
               f"WHERE docs_fts MATCH ? AND {clause} ORDER BY bm25(docs_fts) LIMIT ?")
        return [r[0] for r in self.con.execute(sql, [q, *params, k])]

    def _vector(self, query: str, f: Filters, k: int) -> list[str]:
        n = self.ix.col.count()
        if n == 0:
            return []
        emb = self.ix.embedder.encode([query])
        res = self.ix.col.query(query_embeddings=emb.tolist(), n_results=min(k, n), where=f.to_chroma())
        return res["ids"][0]

    def search(self, query: str, f: Filters, mode: str = "hybrid", rerank: bool = True, top_k: int | None = None) -> list[Hit]:
        k_each, k_final, rrf_k = self.cfg["top_k_each"], top_k or self.cfg["top_k_final"], self.cfg["rrf_k"]
        bm = self._bm25(query, f, k_each) if mode in ("hybrid", "bm25") else []
        vec = self._vector(query, f, k_each) if mode in ("hybrid", "vector") else []
        score: dict[str, float] = {}
        for ranks in (bm, vec):
            for r, did in enumerate(ranks, 1):
                score[did] = score.get(did, 0.0) + 1.0 / (rrf_k + r)
        fused = sorted(score, key=score.get, reverse=True)[:k_each]
        if not fused:
            return []
        rows = {r["doc_id"]: dict(r) for r in self.con.execute(
            f"SELECT * FROM docs WHERE doc_id IN ({','.join('?' * len(fused))})", fused)}
        hits = []
        for did in fused:
            r = rows.get(did)
            if not r:
                continue
            hits.append(Hit(doc_id=did, kind=r["kind"], ref_id=r["ref_id"], title=r["title"], excerpt=r["body"][:700],
                            application=r["application"], category=r["category"], status=r["status"],
                            assignment_group=r["assignment_group"], affected_service=r["affected_service"],
                            cluster_id=r["cluster_id"], created_ts=r["created_ts"], rrf=score[did],
                            bm25_rank=bm.index(did) + 1 if did in bm else None,
                            vec_rank=vec.index(did) + 1 if did in vec else None))
        if rerank:
            sc = self.reranker.score(query, [rows[h.doc_id]["search_text"][:1500] for h in hits])
            for h, s in zip(hits, sc):
                h.rerank = float(s)
            hits.sort(key=lambda h: h.rerank, reverse=True)
        return hits[:k_final]
