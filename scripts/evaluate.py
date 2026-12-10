"""Step 7: evaluation on the held-out TEST split. Writes reports/evaluation.md and .json.
   --runs N additionally runs the full pipeline (incl. DeepSeek if DEEPSEEK_API_KEY is set) on N test tickets."""
import argparse
import csv
import json
import random
import time
import _common  # noqa
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from app import config, db, gate, ingest
from app.evaluation import Harness, ece, retrieval_metrics
from app.filters import Filters
from app.taxonomy import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=0, help="end-to-end runs on test tickets (uses the LLM if a key is set)")
ap.add_argument("--limit", type=int, default=0, help="limit test tickets for a quick run")
a = ap.parse_args()

con = db.connect()
H = Harness(con)
R: dict = {}
rep = config.ROOT / "reports"
rep.mkdir(exist_ok=True)
train = [dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='train'")]
test = [dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='test'")]
if a.limit:
    test = test[:a.limit]
print(f"train={len(train)} test={len(test)} embedder={H.emb.name} reranker={'bge' if H.ret.reranker.ce else 'lexical'}")


def codes(s):
    return json.loads(s) if s and s.startswith("[") else []


# ---------------- classification ----------------
qt = lambda r: ingest.query_text({"title": r["title"], "symptoms": r["symptoms"] or r["description"], "error_codes": codes(r["error_codes"]),
                                  "affected_service": r["affected_service"], "application": r["application"]})
Xte = H.emb.encode([qt(r) for r in test])
meta = [(r["application"], r["environment"]) for r in test]
preds = H.clf.predict(Xte, meta)
tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([r["title"] + " " + r["description"] for r in train])
Xtr_t, Xte_t = tf.transform([r["title"] + " " + r["description"] for r in train]), tf.transform([r["title"] + " " + r["description"] for r in test])
cls = {}
for lab in LABELS:
    y = [r[lab] for r in test]
    base = LogisticRegression(max_iter=2000).fit(Xtr_t, [r[lab] for r in train])
    cls[lab] = {"macro_f1": f1_score(y, [p[lab]["top"] for p in preds], average="macro"),
                "baseline_macro_f1": f1_score(y, base.predict(Xte_t), average="macro")}
true_p = [r["priority"] for r in test]
crit = [i for i, p in enumerate(true_p) if p in ("P1", "P2")]
cls["p1p2_underrated_share"] = float(np.mean([preds[i]["priority"]["top"] in ("P3", "P4") for i in crit])) if crit else None
Xtr = H.emb.encode([qt(r) for r in train])
Xf_tr, Xf_te = H.clf._X(Xtr, [(r["application"], r["environment"]) for r in train]), H.clf._X(Xte, meta)
unc = LogisticRegression(max_iter=2000, C=4.0).fit(Xf_tr, [r["category"] for r in train])
pu = unc.predict_proba(Xf_te)
cls["ece_category"] = ece(np.array([p["category"]["prob"] for p in preds]), np.array([p["category"]["top"] == r["category"] for p, r in zip(preds, test)]).astype(float))
cls["ece_category_uncalibrated"] = ece(pu.max(1), (unc.classes_[pu.argmax(1)] == np.array([r["category"] for r in test])).astype(float))
R["classification"] = cls

# ---------------- retrieval ----------------
cluster_of = {r[0]: r[1] for r in con.execute("SELECT doc_id, cluster_id FROM docs")}
n_rel = int(np.median([c for _, c in con.execute("SELECT cluster_id, COUNT(*) FROM docs WHERE kind='ticket' AND status='resolved' GROUP BY cluster_id")]))


def run_mode(mode, rerank):
    rc, ha = [], []
    for r in test:
        hits = H.ret.search(qt(r), Filters(kinds=("ticket",), only_resolved_tickets=True, access_level=3), mode=mode, rerank=rerank)
        rc.append([h.cluster_id for h in hits]); ha.append([h.application for h in hits])
    return retrieval_metrics(rc, [r["cluster_id"] for r in test], ha, [r["application"] for r in test], n_rel)


t0 = time.time()
R["retrieval"] = {"hybrid+rerank": run_mode("hybrid", True), "bm25_only": run_mode("bm25", False), "vector_only": run_mode("vector", False)}
print(f"retrieval eval {time.time() - t0:.0f}s")

# ---------------- confidence gate ----------------
th = gate.thresholds()
lb = json.load(open(config.path("db").parent / "eval_lowband.json"))
low_bands = [H.run(x["title"], x["description"])["gate"]["band"] for x in lb]
ans = [H.run(r["title"], r["description"], r["application"], r["environment"])["gate"]["band"] for r in test]
by_kind = {k: float(np.mean([b == "low" for b, x in zip(low_bands, lb) if x["kind"] == k])) for k in ("vague", "novel", "contradictory")}
R["gate"] = {"low_band_recall": float(np.mean([b == "low" for b in low_bands])), "low_band_recall_by_kind": by_kind,
             "false_escalation": float(np.mean([b == "low" for b in ans])), "coverage": float(np.mean([b != "low" for b in ans])),
             "band_mix": {b: float(np.mean([x == b for x in ans])) for b in ("high", "medium", "low")}, "thresholds": th}

# ---------------- end-to-end (optional) ----------------
if a.runs:
    from app.pipeline import Assistant, replay_check
    asst = Assistant(con=con, embedder=H.emb, reranker=H.ret.reranker, classifier=H.clf)
    sample = random.Random(1).sample(test, min(a.runs, len(test)))
    outs = []
    for r in sample:
        o = asst.analyze(r["title"], r["description"], "carol", r["application"], r["affected_service"], r["environment"], ticket_id=r["id"])
        o["_true_cluster"] = r["cluster_id"]
        outs.append(o)
    runs = [asst.get_run(o["run_id"]) for o in outs]
    gen = [o for o in outs if o["resolution"]]
    dropped = sum(len(o["dropped_steps"]) for o in outs)
    kept = sum(len(p["steps"]) for o in gen for p in o["resolution"]["paths"])
    lat = lambda os_: float(np.mean([o["latency_ms"] for o in os_]) / 1000) if os_ else None
    split = lambda m: [o for o in outs if o["llm_model"] == m]
    R["end_to_end"] = {"n": len(outs), "coverage": len(gen) / len(outs), "replay_rate": float(np.mean([x["replay_check"]["ok"] for x in runs])),
                       "citation_precision": kept / (kept + dropped) if kept + dropped else None,
                       "latency_s": {"all": lat(outs), "flash": lat(split("deepseek-flash")), "pro": lat(split("deepseek-v4-pro"))},
                       "cost_usd_per_ticket": {"flash": float(np.mean([o["cost_usd"] for o in split("deepseek-flash")] or [0])),
                                               "pro": float(np.mean([o["cost_usd"] for o in split("deepseek-v4-pro")] or [0]))},
                       "pro_share": float(np.mean([o["llm_model"] == "deepseek-v4-pro" for o in outs]))}
    with open(rep / "analyst_rating_sheet.csv", "w", newline="") as f:  # for the 50-ticket analyst rating (FR-03)
        w = csv.writer(f)
        w.writerow(["run_id", "ticket_title", "recommendation_first_path", "relevant_1to5", "actionable_1to5", "supported_1to5"])
        for o, r in zip(outs, sample):
            p = o["resolution"]["paths"][0] if o["resolution"] else None
            w.writerow([o["run_id"], r["title"], json.dumps(p) if p else "(escalated)", "", "", ""])

json.dump(R, open(rep / "evaluation.json", "w"), indent=1)

# ---------------- report ----------------
f = lambda x: "n/a" if x is None else f"{x:.3f}"
ok = lambda c: "PASS" if c else "below target"
L = ["# Evaluation report", "", "Held-out **test split** (future tickets, 15%). Dataset is **synthetic** (templates), so scores are optimistic; targets are proposed starting points.", "",
     f"Embedder: `{H.emb.name}` · reranker: `{'bge-reranker-v2-m3' if H.ret.reranker.ce else 'lexical fallback'}` · test tickets: {len(test)}", "", "## Classification", "",
     "| Label | Macro-F1 | TF-IDF+LR baseline | Target |", "|---|---|---|---|"]
for lab, t in zip(LABELS, ("0.85+", "-", "0.75+", "-")):
    L.append(f"| {lab} | {f(cls[lab]['macro_f1'])} | {f(cls[lab]['baseline_macro_f1'])} | {t} |")
L += ["", f"- P1/P2 predicted as P3/P4: **{f(cls['p1p2_underrated_share'])}** (target < 0.05) {ok((cls['p1p2_underrated_share'] or 0) < .05)}",
      f"- Category ECE: **{f(cls['ece_category'])}** calibrated vs {f(cls['ece_category_uncalibrated'])} uncalibrated (target < 0.05) {ok(cls['ece_category'] < .05)}", "",
      "## Retrieval (duplicate / related tickets)", "", "| Method | Recall@5 | MRR | nDCG@10 | Hard-negative rate |", "|---|---|---|---|---|"]
for k, m in R["retrieval"].items():
    L.append(f"| {k} | {f(m['recall@5'])} | {f(m['mrr'])} | {f(m['ndcg@10'])} | {f(m['hard_negative_rate'])} |")
h = R["retrieval"]["hybrid+rerank"]
L += ["", f"Targets: Recall@5 0.80+ {ok(h['recall@5'] >= .8)}, MRR 0.65+ {ok(h['mrr'] >= .65)}, hard-negative < 0.10 {ok(h['hard_negative_rate'] < .1)}. "
      "Hard negative = a same-application ticket from a different issue ranked above the first true match.", "", "## Confidence gate", ""]
g = R["gate"]
L += [f"- Low-band recall on vague/novel/contradictory tickets: **{f(g['low_band_recall'])}** (target 0.90+) {ok(g['low_band_recall'] >= .9)}; by kind: {json.dumps({k: round(v, 2) for k, v in by_kind.items()})}",
      f"- False escalation on answerable test tickets: **{f(g['false_escalation'])}** (target < 0.15) {ok(g['false_escalation'] < .15)}",
      f"- Coverage (tickets that get a written fix): **{f(g['coverage'])}**; band mix {json.dumps({k: round(v, 2) for k, v in g['band_mix'].items()})}", f"- Thresholds: `{json.dumps(th['low'])}` low / `{json.dumps(th['high'])}` high", ""]
if a.runs:
    e = R["end_to_end"]
    L += ["## End-to-end sample", "", f"{e['n']} test tickets through the full pipeline (LLM {'on' if config.api_key() else 'OFF: no DEEPSEEK_API_KEY, so only retrieval/gate/escalation were exercised'}).", "",
          f"- Replay rate: **{f(e['replay_rate'])}** (target 1.00) · coverage {f(e['coverage'])} · citation precision {f(e['citation_precision'])} (target 0.95+)",
          f"- Latency s: {json.dumps({k: (round(v, 2) if v else None) for k, v in e['latency_s'].items()})} · cost/ticket: {json.dumps(e['cost_usd_per_ticket'])} · Pro share {f(e['pro_share'])}",
          "- Analyst ratings (relevant/actionable/supported) need a human: fill `reports/analyst_rating_sheet.csv`.", ""]
L += ["## Not measured here", "", "- **MTTR**: run `python scripts/simulate_mttr.py` (a replay simulation, not a live measurement).",
      "- **Useful share** comes from analyst feedback in the console (`GET /metrics/feedback`)."]
(rep / "evaluation.md").write_text("\n".join(L))
print("\n".join(L))
