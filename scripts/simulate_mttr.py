"""FR-09 MTTR SIMULATION (not a live measurement). Replays test tickets: manual handling time is the ticket's own
resolved_at - created_at; assisted time applies a per-band time-saving factor to it. The factors are ASSUMPTIONS
(or measured from a timed analyst / scripted proxy, which you pass in via --factors) - say so in the report.
Writes simulated tickets as handled_with_assistant=1 copies so the dashboard can compare the two groups."""
import argparse
import json
from datetime import datetime, timedelta
import _common  # noqa
from app import db, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--factors", default='{"high": 0.55, "medium": 0.75, "low": 1.0}', help="assisted/manual time ratio per confidence band")
ap.add_argument("--reset", action="store_true", help="remove previous simulated rows first")
a = ap.parse_args()
fac = json.loads(a.factors)
con = db.connect()
if a.reset:
    con.execute("DELETE FROM tickets WHERE id LIKE 'SIM-%'")
rows = [dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='test' AND resolved_at IS NOT NULL")]
# use the real gate band per ticket if analysis runs exist, else the observed band mix is unknown -> round-robin over bands for the replay
bands = {r["ticket_id"]: r["confidence_band"] for r in con.execute("SELECT ticket_id, confidence_band FROM analysis_runs")}
cyc = ["high", "medium", "low"]
fmt = "%Y-%m-%dT%H:%M:%SZ"
for i, r in enumerate(rows):
    if i % 2:  # half the test tickets stay manual (control group)
        continue
    band = bands.get(r["id"], cyc[i % 3])
    dur = datetime.strptime(r["resolved_at"], fmt) - datetime.strptime(r["created_at"], fmt)
    new = {**r, "id": "SIM-" + r["id"], "handled_with_assistant": 1, "split": "sim",
           "resolved_at": (datetime.strptime(r["created_at"], fmt) + dur * fac[band]).strftime(fmt)}
    con.execute(f"INSERT OR REPLACE INTO tickets ({','.join(new)}) VALUES ({','.join('?' * len(new))})", list(new.values()))
con.commit()
print(json.dumps(metrics.mttr(con, category=None), indent=1))
print("SIMULATION: assisted times = manual time x factor", fac)
