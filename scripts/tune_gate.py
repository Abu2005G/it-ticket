"""Step 5: tune confidence-gate thresholds on the VALIDATION split (+ the vague/novel/contradictory set)."""
import itertools
import json
import _common  # noqa
import numpy as np
from app import config, db, gate
from app.config import get_config

from app.evaluation import Harness
con = db.connect()
H = Harness(con)


def features(title, desc, app="", env=""):
    d = H.run(title, desc, app, env)["gate"]
    return d["cat_prob"], d["top_rerank"], d["agreement"], d["has_hits"]


val = [dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='val'")]
ans = [features(r["title"], r["description"], r["application"], r["environment"]) for r in val]
low = [features(x["title"], x["description"]) for x in json.load(open(config.path("db").parent / "eval_lowband.json"))]
print(f"{len(ans)} answerable val tickets, {len(low)} low-band cases")

best = None
for lc, lr, la in itertools.product([0.3, 0.4, 0.5, 0.6], [0.2, 0.3, 0.4, 0.5, 0.6], [0.34, 0.5]):
    th = {"high": get_config()["gate"]["high"], "low": {"cat_prob": lc, "rerank": lr, "agreement": la}}
    fe = np.mean([gate.band_from(c, r, a, th, h) == "low" for c, r, a, h in ans])
    rec = np.mean([gate.band_from(c, r, a, th, h) == "low" for c, r, a, h in low])
    ok = fe <= 0.15
    if ok and (best is None or rec > best[0] or (rec == best[0] and fe < best[1])):
        best = (rec, fe, th["low"])
# set High from the answerable score distribution: a high band should be reliably correct, so use upper-median cut-offs
cp, rr, ag = (np.array([a[i] for a in ans]) for i in range(3))
high = {"cat_prob": round(float(np.percentile(cp, 40)), 2), "rerank": round(float(np.percentile(rr, 40)), 2), "agreement": 0.67}
if best is None:
    print("no low-threshold set met false-escalation <= 15%; keeping config defaults")
else:
    out = {"low": best[2], "high": high}
    p = config.path("gate_thresholds")
    p.write_text(json.dumps(out, indent=1))
    print(f"low-band recall {best[0]:.2%}, false escalation {best[1]:.2%} -> {out}\nwrote {p}")
