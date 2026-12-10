"""Shared evaluation helpers: retrieval/classification features for a ticket row, and metric functions."""
from __future__ import annotations

import json

import numpy as np

from . import gate, ingest
from .config import get_config
from .filters import Filters
from .indexer import Indexer
from .models import Embedder, Reranker
from .retriever import Retriever
from .classifier import Classifier


class Harness:
    def __init__(self, con):
        self.con = con
        self.emb = Embedder()
        self.ret = Retriever(Indexer(con, self.emb), Reranker(self.emb))
        self.clf = Classifier.load()

    def run(self, title, desc, app="", env="", service="") -> dict:
        n = ingest.normalise(title, desc, application=app, environment=env, affected_service=service)
        q = ingest.query_text(n)
        pred = self.clf.predict(self.emb.encode([q]), [(app, env)])[0]
        f = Filters(access_level=3, only_resolved_tickets=True)
        if pred["category"]["prob"] >= get_config()["retrieval"]["category_filter_min_prob"]:
            f.category = pred["category"]["top"]
        hits = [h.to_dict() for h in self.ret.search(q, f)]
        d = gate.score(pred, hits, th=getattr(self, "th", None))
        return {"pred": pred, "hits": hits, "gate": d, "query": q}


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs > lo) & (probs <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - probs[m].mean())
    return float(out)


def retrieval_metrics(ranked_clusters: list[list[str]], true_cluster: list[str], apps: list[list[str]], q_apps: list[str], relevant_total: int = 10) -> dict:
    rec5, rr, ndcg, hardneg = [], [], [], []
    for rc, tc, ha, qa in zip(ranked_clusters, true_cluster, apps, q_apps):
        rel = [c == tc for c in rc[:10]]
        rec5.append(any(rel[:5]))
        first = next((i for i, r in enumerate(rel) if r), None)
        rr.append(1 / (first + 1) if first is not None else 0.0)
        dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(rel) if r)
        idcg = sum(1 / np.log2(i + 2) for i in range(min(10, relevant_total)))
        ndcg.append(dcg / idcg if idcg else 0.0)
        look = [i for i, (c, a) in enumerate(zip(rc[:10], ha[:10])) if c != tc and a == qa]  # keyword-only lookalikes: same app, wrong cluster
        hardneg.append(bool(look) and (first is None or look[0] < first))
    return {"recall@5": float(np.mean(rec5)), "mrr": float(np.mean(rr)), "ndcg@10": float(np.mean(ndcg)), "hard_negative_rate": float(np.mean(hardneg))}
