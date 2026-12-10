"""The per-ticket pipeline: ingest -> classify -> retrieve -> gate -> route -> generate -> citation check -> audit."""
from __future__ import annotations

import hashlib
import json
import time
import uuid

from . import citations, db, duplicates, gate, ingest, router
from .classifier import Classifier
from .config import get_config
from .db import jdump, now_iso
from .filters import Filters
from .indexer import Indexer
from .llm import PROMPT_VERSION, LLMClient, LLMOutputInvalid, LLMUnavailable, Resolution
from .models import Embedder, Reranker
from .retriever import Retriever
from .taxonomy import categories

VERDICTS = {"useful", "incorrect", "unresolved"}


class AccessError(Exception):
    pass


class Assistant:
    def __init__(self, con=None, embedder=None, reranker=None, llm=None, classifier=None):
        self.cfg = get_config()
        self.con = con or db.connect()
        db.init_db(self.con)
        self.embedder = embedder or Embedder()
        self.reranker = reranker or Reranker(self.embedder)
        self.indexer = Indexer(self.con, self.embedder)
        self.retriever = Retriever(self.indexer, self.reranker)
        self.classifier = classifier or Classifier.load()
        self.llm = llm or LLMClient()

    # ---- helpers ----------------------------------------------------------------
    def user(self, analyst: str) -> dict:
        u = self.cfg["users"].get(analyst)
        if not u:
            raise AccessError(f"unknown analyst '{analyst}'")
        return u

    def _next_ticket_id(self) -> str:
        r = self.con.execute("SELECT MAX(CAST(SUBSTR(id, 3) AS INTEGER)) FROM tickets").fetchone()[0] or 10000
        return f"T-{r + 1}"

    def classify(self, n: dict) -> dict:
        emb = self.embedder.encode([ingest.query_text(n)])
        pred = self.classifier.predict(emb, [(n["application"], n["environment"])])[0]
        c = pred["category"]
        pred["tiebreak"] = None
        if c["runner_up"] and c["prob"] - c["runner_up_prob"] < self.cfg["classifier"]["tiebreak_margin"]:
            pick = self.llm.tiebreak(f"{n['title']}. {n['description']}", [c["top"], c["runner_up"]])
            if pick and pick != c["top"]:
                pred["tiebreak"] = {"from": c["top"], "to": pick}
                c["top"], c["runner_up"] = pick, c["top"]
        return pred

    # ---- main entry point -------------------------------------------------------
    def analyze(self, title: str, description: str, analyst: str, application: str = "", affected_service: str = "",
                environment: str = "", ticket_id: str | None = None, created_at: str | None = None,
                user_filters: dict | None = None) -> dict:
        t0 = time.time()
        user = self.user(analyst)
        n = ingest.normalise(title, description, application=application, affected_service=affected_service, environment=environment)
        masked_input = json.dumps({k: n[k] for k in ("title", "description", "application", "affected_service", "environment")}, ensure_ascii=False)

        created_at = created_at or now_iso()
        with db.write_tx(self.con):  # existence check, next id and insert are one atomic step under concurrent requests
              exists = ticket_id and self.con.execute("SELECT 1 FROM tickets WHERE id=?", (ticket_id,)).fetchone()
              if not exists:
                  ticket_id = ticket_id or self._next_ticket_id()
                  self.con.execute(
                      "INSERT INTO tickets (id,title,description,symptoms,error_codes,application,affected_service,environment,status,"
                      "assignment_group,access_level,created_at,handled_with_assistant,is_synthetic) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ticket_id, n["title"], n["description"], n["symptoms"], jdump(n["error_codes"]), n["application"], n["affected_service"],
                       n["environment"], "open", None, 1, created_at, 0, 0))

        qtext = ingest.query_text(n)
        pred = self.classify(n)
        cat, cat_prob = pred["category"]["top"], pred["category"]["prob"]

        f = Filters(**{k: v for k, v in (user_filters or {}).items() if k in Filters.__dataclass_fields__ and k not in ("access_level", "exclude_ids")},
                    access_level=user["access_level"], only_resolved_tickets=True, exclude_ids=(ticket_id,))
        if not f.category and cat_prob >= self.cfg["retrieval"]["category_filter_min_prob"]:
            f.category = cat  # hard filter only when the classifier is confident
        hits = self.retriever.search(qtext, f)
        hit_dicts = [h.to_dict() for h in hits]
        dups = duplicates.find(self.retriever, qtext, n["affected_service"], user["access_level"], exclude_id=ticket_id)

        detail = gate.score(pred, hit_dicts)
        escalate_to = self.cfg["assignment_groups"].get(cat)
        rec, model_used, routing_reason, tin, tout, cost, mver, prompt = None, None, "", 0, 0, 0.0, "none", ""
        dropped: list = []
        review_flag = False

        if detail["band"] != "low":
            evidence = hit_dicts[: self.cfg["retrieval"]["evidence_k"]]
            ev_map = {e["ref_id"]: e["excerpt"] for e in evidence}
            model, routing_reason = router.pick(detail["band"], pred)
            r = self.cfg["llm"]["routing"]
            tried_pro = model == r["pro_model"]
            while True:
                try:
                    parsed, res, prompt = self.llm.resolve(masked_input, evidence, model)
                    tin, tout, cost = tin + res.tokens_in, tout + res.tokens_out, cost + res.cost_usd
                    model_used, mver = res.model, res.model_version
                    rec, rate, dropped = citations.check(parsed.model_dump(), ev_map)
                    ok = rate >= self.cfg["gate"]["citation_low_below"] and rec["paths"]
                except LLMOutputInvalid:
                    ok, rate, rec = False, 0.0, None
                except LLMUnavailable:
                    review_flag, rec, ok, rate = True, None, True, 0.0  # no written fix; matches still returned
                    break
                if ok or tried_pro or not r["retry_on_pro_if_flash_fails"]:
                    break
                model, tried_pro, routing_reason = r["pro_model"], True, routing_reason + "+flash_failed_retry_pro"
            if rec is None and not review_flag:
                detail = gate.after_generation(detail, 0.0, 0)  # invalid output twice -> Low
            if rec is not None:
                detail = gate.after_generation(detail, rate, len(rec["paths"]))
            if rec is not None and detail["band"] == "low":
                rec = None  # not enough supported steps: escalate instead of showing a shaky fix
            if rec is not None:
                rec["confidence"] = detail["band"]
        else:
            routing_reason = "gate_low_no_llm"

        escalation = None
        if detail["band"] == "low" or rec is None:
            top_ticket = next((h for h in hit_dicts if h["kind"] == "ticket" and h["assignment_group"]), None)
            escalation = {"to": escalate_to or (top_ticket or {}).get("assignment_group"),
                          "clarifying_question": gate.clarifying_question(n), "needs_human_review": True,
                          "reason": "llm_unavailable" if review_flag else "low_confidence_evidence"}

        recommended_at = now_iso()
        run_id = "R-" + uuid.uuid4().hex[:10]
        llm_label = "fallback" if mver == "fallback" else model_used
        with db.write_tx(self.con):
            self.con.execute(
                "INSERT INTO analysis_runs VALUES (" + ",".join("?" * 23) + ")",
                (run_id, ticket_id, analyst, hashlib.sha256(masked_input.encode()).hexdigest(), masked_input, jdump(pred),
                 jdump([{"source_id": h["ref_id"], "kind": h["kind"], "score": round(h["rerank"], 4), "rrf": round(h["rrf"], 5), "excerpt": h["excerpt"],
                         "category": h["category"], "assignment_group": h["assignment_group"]} for h in hit_dicts]),
                 jdump(rec) if rec else None, detail["band"], jdump({**detail, "dropped_steps": dropped}), jdump(dups), jdump(escalation),
                 llm_label, routing_reason, tin, tout, cost, PROMPT_VERSION, prompt, mver, int((time.time() - t0) * 1000), recommended_at, None))
            self.con.execute("UPDATE tickets SET recommended_at=? WHERE id=?", (recommended_at, ticket_id))
        if not exists:
            self.indexer.index_ticket(ticket_id)  # new open tickets become duplicate-detection candidates

        return {"run_id": run_id, "ticket_id": ticket_id, "predictions": pred, "matches": hit_dicts, "duplicates": dups,
                "resolution": rec, "confidence_band": detail["band"], "gate": detail, "escalation": escalation,
                "llm_model": llm_label, "routing_reason": routing_reason, "model_version": mver, "dropped_steps": dropped,
                "tokens_in": tin, "tokens_out": tout, "cost_usd": round(cost, 6), "latency_ms": int((time.time() - t0) * 1000),
                "recommended_at": recommended_at}

    # ---- search (FR-02, FR-07) --------------------------------------------------
    def search(self, q: str, analyst: str, **filters) -> list[dict]:
        user = self.user(analyst)
        f = Filters(**{k: v for k, v in filters.items() if v and k in Filters.__dataclass_fields__}, access_level=user["access_level"])
        return [h.to_dict() for h in self.retriever.search(ingest.mask_pii(q), f)]

    # ---- feedback + resolve (FR-06, FR-09) ---------------------------------------
    def add_feedback(self, run_id: str, target_type: str, target_id: str, verdict: str, comment: str = "", reviewer: str = "") -> str:
        if verdict not in VERDICTS or target_type not in ("match", "recommendation"):
            raise ValueError("verdict must be useful|incorrect|unresolved; target_type match|recommendation")
        if not self.con.execute("SELECT 1 FROM analysis_runs WHERE id=?", (run_id,)).fetchone():
            raise KeyError(run_id)
        fid = "F-" + uuid.uuid4().hex[:10]
        with db.write_tx(self.con):
              self.con.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?,?,?)",
                               (fid, run_id, target_type, target_id, verdict, ingest.mask_pii(comment or ""), reviewer, now_iso()))
              if target_type == "recommendation":
                  self.con.execute("UPDATE analysis_runs SET reviewer_decision=? WHERE id=?", (verdict, run_id))
        return fid

    def resolve(self, ticket_id: str, recommendation_used: bool, resolution_notes: str | None = None,
                resolved_at: str | None = None, labels: dict | None = None) -> dict:
        t = self.con.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if not t:
            raise KeyError(ticket_id)
        run = self.con.execute("SELECT * FROM analysis_runs WHERE ticket_id=? ORDER BY recommended_at DESC LIMIT 1", (ticket_id,)).fetchone()
        pred = json.loads(run["predictions"]) if run else {}
        labels = labels or {}
        vals = {lab: labels.get(lab) or (pred.get(lab) or {}).get("top") for lab in ("category", "subcategory", "priority", "intent")}
        used = int(bool(recommendation_used and run))
        with db.write_tx(self.con):
            self.con.execute(
                "UPDATE tickets SET status='resolved', resolved_at=?, handled_with_assistant=?, resolution_notes=COALESCE(?,resolution_notes),"
                "category=?, subcategory=?, priority=?, intent=?, assignment_group=COALESCE(assignment_group,?) WHERE id=?",
                (resolved_at or now_iso(), used, ingest.mask_pii(resolution_notes) if resolution_notes else None, vals["category"], vals["subcategory"],
                 vals["priority"], vals["intent"], self.cfg["assignment_groups"].get(vals["category"]), ticket_id))
        self.indexer.index_ticket(ticket_id)  # a closed ticket is indexed as resolved evidence
        return dict(self.con.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone())

    def get_run(self, run_id: str) -> dict:
        r = self.con.execute("SELECT * FROM analysis_runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            raise KeyError(run_id)
        out = dict(r)
        for k in ("predictions", "evidence", "recommendation", "gate_detail", "duplicates", "escalation"):
            out[k] = json.loads(out[k]) if out[k] else None
        out["replay_check"] = replay_check(self.con, out)
        return out


def replay_check(con, run: dict) -> dict:
    """FR-08: can this run be rebuilt from its audit record alone? (input hash, evidence ids, schema, gate decision)."""
    problems = []
    if hashlib.sha256(run["masked_input"].encode()).hexdigest() != run["input_hash"]:
        problems.append("input_hash_mismatch")
    if run.get("recommendation"):
        try:
            Resolution.model_validate(run["recommendation"])
        except Exception:
            problems.append("recommendation_schema")
    for e in run.get("evidence") or []:
        if not con.execute("SELECT 1 FROM tickets WHERE id=? UNION SELECT 1 FROM kb_articles WHERE id=? OR ? LIKE id || '.%'",
                           (e["source_id"], e["source_id"], e["source_id"])).fetchone():
            problems.append(f"missing_evidence:{e['source_id']}")
    d = run.get("gate_detail") or {}
    if d:
        before = gate.band_from(d["cat_prob"], d["top_rerank"], d["agreement"], d["thresholds"], d.get("has_hits", True))
        if before != d.get("band_before_llm", d["band"]):
            problems.append("gate_mismatch")
    if not (run.get("predictions") and run.get("prompt_version") and run.get("recommended_at")):
        problems.append("missing_fields")
    return {"ok": not problems, "problems": problems}
