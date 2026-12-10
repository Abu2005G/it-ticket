"""End-to-end on a small throwaway dataset with offline embeddings and a fake LLM (no network, no model downloads)."""
import json

import pytest

from app import config, db, synth
from app.classifier import Classifier
from app.indexer import Indexer
from app.llm import LLMResult, LLMUnavailable, Resolution
from app.models import Embedder, Reranker
from app.pipeline import Assistant, replay_check
from app.taxonomy import LABELS
from app import ingest


class FakeLLM:
    def __init__(self, fail=False):
        self.fail, self.models = fail, []

    def tiebreak(self, *a, **k):
        return None

    def resolve(self, masked, evidence, model):
        self.models.append(model)
        if self.fail:
            raise LLMUnavailable("down")
        e = evidence[0]
        text = e["excerpt"].split("Resolution:")[-1].strip()[:160]
        res = Resolution.model_validate({"confidence": "high", "paths": [{"title": "Fix", "why": "x", "steps": [{"text": text, "evidence": [e["ref_id"]]}]}]})
        return res, LLMResult("{}", model, 100, 50, 0.0001, "api"), "PROMPT"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    cfg = config.get_config()
    old = dict(cfg["paths"])
    cfg["paths"].update(db=str(d / "t.db"), chroma=str(d / "chroma"), models=str(d / "models"), gate_thresholds=str(d / "models/g.json"))
    con = db.connect(); db.init_db(con)
    data = synth.generate(400, n_open=10, seed=3)
    synth.load_into_db(con, data)
    emb = Embedder(backend="hashing")
    rr = Reranker(emb, backend="lexical")
    Indexer(con, emb).rebuild(("train", "open"))
    rows = [dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='train'")]
    X = emb.encode([ingest.query_text({"title": r["title"], "symptoms": r["symptoms"], "error_codes": [], "affected_service": r["affected_service"], "application": r["application"]}) for r in rows])
    clf = Classifier().fit(X, [(r["application"], r["environment"]) for r in rows], {l: [r[l] for r in rows] for l in LABELS})
    yield con, emb, rr, clf
    cfg["paths"].update(old)


def make(env, llm):
    con, emb, rr, clf = env
    return Assistant(con=con, embedder=emb, reranker=rr, classifier=clf, llm=llm)


def test_analyze_feedback_resolve_audit(env):
    con = env[0]
    a = make(env, FakeLLM())
    out = a.analyze("Outlook will not open, profile error", "Outlook shows cannot start Microsoft Outlook with 0x800CCC0E. It hangs at the splash screen. Thanks, Priya Nair priya@acme.com",
                    "alice", application="Outlook", affected_service="Exchange Online")
    assert out["predictions"]["category"]["top"] == "email"
    assert out["matches"] and out["confidence_band"] in ("high", "medium")
    assert out["resolution"] and out["resolution"]["paths"][0]["steps"][0]["evidence"]
    run = a.get_run(out["run_id"])
    assert "priya" not in run["masked_input"].lower() and "<EMAIL>" in run["masked_input"]
    assert run["replay_check"]["ok"], run["replay_check"]
    fid = a.add_feedback(out["run_id"], "recommendation", out["run_id"], "useful", reviewer="alice")
    assert fid.startswith("F-")
    t = a.resolve(out["ticket_id"], True, "Rebuilt the profile.")
    assert t["status"] == "resolved" and t["handled_with_assistant"] == 1 and t["category"] == "email"
    assert con.execute("SELECT status FROM docs WHERE doc_id=?", (out["ticket_id"],)).fetchone()[0] == "resolved"


def test_low_confidence_skips_llm_and_escalates(env):
    llm = FakeLLM()
    out = make(env, llm).analyze("Doesn't work", "", "alice")
    assert out["confidence_band"] == "low" and out["resolution"] is None and out["escalation"]["to"]
    assert llm.models == []  # gate Low means no LLM call


def test_llm_down_returns_matches_flagged(env):
    out = make(env, FakeLLM(fail=True)).analyze("Cannot print to floor 2 printer", "Printer shows error 79 and jobs are stuck in the queue.", "alice", application="HP LaserJet")
    if out["confidence_band"] != "low":
        assert out["resolution"] is None and out["escalation"]["needs_human_review"] and out["matches"]


def test_access_level_is_enforced_before_ranking(env):
    con = env[0]
    a = make(env, FakeLLM())
    assert {h["ref_id"] for h in a.search("Outlook profile", "alice")}.isdisjoint(
        {r[0] for r in con.execute("SELECT doc_id FROM docs WHERE access_level > 1")})
    assert a.search("Outlook profile", "carol")


def test_filters_applied_to_both_indexes(env):
    a = make(env, FakeLLM())
    for h in a.search("login problem", "carol", category="access", status="resolved"):
        assert h["category"] == "access" and (h["kind"] == "kb" or h["status"] == "resolved")


def test_concurrent_analyze_is_thread_safe(env):
    """The API serves sync endpoints from a thread pool: concurrent analyses must not share a sqlite connection or race on ids."""
    from concurrent.futures import ThreadPoolExecutor
    a = make(env, FakeLLM())
    jobs = [("Outlook will not open", "Outlook hangs at the splash screen with 0x800CCC0E."),
            ("Cannot print to floor 2 printer", "Printer shows error 79 and jobs are stuck in the queue."),
            ("VPN drops every few minutes", "The VPN tunnel disconnects from home wifi.")] * 8
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(a.analyze, t, d, "alice") for t, d in jobs]
        futs += [ex.submit(a.search, t, "bob") for t, _ in jobs]
        results = [f.result() for f in futs]  # re-raises any thread's exception
    ids = [r["ticket_id"] for r in results[:len(jobs)]]
    assert len(set(ids)) == len(jobs)
    assert env[0].execute(f"SELECT COUNT(*) FROM analysis_runs WHERE ticket_id IN ({','.join('?' * len(ids))})", ids).fetchone()[0] == len(jobs)


def test_failed_write_does_not_leave_transaction_open(tmp_path):
    """A write that fails mid-transaction must roll back; otherwise the pooled thread's connection keeps the lock
    (other writers then hit 'database is locked') and its next request fails with 'transaction within a transaction'."""
    con = db.connect(tmp_path / "x.db")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    con.commit()
    with pytest.raises(Exception):
        with db.write_tx(con):
            con.execute("INSERT INTO t VALUES (1)")
            con.execute("INSERT INTO t VALUES (1)")  # UNIQUE violation
    assert not con.in_transaction
    with db.write_tx(con):  # the same thread's connection is usable again
        con.execute("INSERT INTO t VALUES (2)")
    assert [r[0] for r in con.execute("SELECT id FROM t")] == [2]
