"""Feedback loop: export Useful/Incorrect pairs for reranker fine-tuning and retrain the classifier on train+val
(+ analyst-closed tickets). The reranker itself is not fine-tuned here; the pairs file is the training set for that step."""
import json
import _common  # noqa
from app import config, db

con = db.connect()
pairs = []
for r in con.execute("SELECT f.verdict, f.target_id, a.masked_input, d.search_text FROM feedback f JOIN analysis_runs a ON a.id=f.run_id "
                     "JOIN docs d ON d.doc_id=f.target_id WHERE f.target_type='match' AND f.verdict IN ('useful','incorrect')"):
    q = json.loads(r["masked_input"])
    pairs.append({"query": f"{q['title']} {q['description']}", "doc": r["search_text"], "label": 1 if r["verdict"] == "useful" else 0})
out = config.path("db").parent / "reranker_pairs.jsonl"
out.write_text("\n".join(json.dumps(p) for p in pairs))
print(f"wrote {len(pairs)} reranker pairs -> {out}")
n = con.execute("UPDATE tickets SET split='train' WHERE split IS NULL AND status='resolved' AND category IS NOT NULL").rowcount
con.commit()
print(f"{n} analyst-closed tickets added to the classifier training split; now run: python scripts/train.py --splits train,val")
