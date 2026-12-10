"""Step 3: train + calibrate the classifier on the train split; report macro-F1 on validation."""
import argparse
import _common  # noqa
import numpy as np
from sklearn.metrics import f1_score
from app import db, ingest
from app.classifier import Classifier
from app.models import Embedder
from app.taxonomy import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="train", help="training splits (retrain uses train,val)")
a = ap.parse_args()
con = db.connect()
emb = Embedder()


def load(splits):
    q = f"SELECT * FROM tickets WHERE split IN ({','.join('?' * len(splits))}) AND category IS NOT NULL"
    rows = [dict(r) for r in con.execute(q, splits)]
    texts = [ingest.query_text({"title": r["title"], "symptoms": r["symptoms"] or r["description"], "error_codes": eval_codes(r["error_codes"]),
                                "affected_service": r["affected_service"], "application": r["application"]}) for r in rows]
    return rows, emb.encode(texts), [(r["application"], r["environment"]) for r in rows]


def eval_codes(s):
    import json
    return json.loads(s) if s and s.startswith("[") else []


rows, X, meta = load(a.splits.split(","))
clf = Classifier().fit(X, meta, {l: [r[l] for r in rows] for l in LABELS})
clf.save()
print(f"trained on {len(rows)} tickets ({emb.name})")
vr, VX, vmeta = load(["val"])
if vr:
    preds = clf.predict(VX, vmeta)
    for l in LABELS:
        print(f"val macro-F1 {l:12s} {f1_score([r[l] for r in vr], [p[l]['top'] for p in preds], average='macro'):.3f}")
