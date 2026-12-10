"""Step 1: generate the synthetic dataset, taxonomy and KB; load into SQLite."""
import argparse
import _common  # noqa
from app import config, db, synth

ap = argparse.ArgumentParser()
ap.add_argument("--tickets", type=int, default=2000)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

p = config.path("db")
if p.exists():
    p.unlink()
con = db.connect()
db.init_db(con)
data = synth.generate(a.tickets, seed=a.seed)
synth.load_into_db(con, data)
synth.save_lowband(data, config.path("db").parent / "eval_lowband.json")
print(f"tickets={len(data['tickets'])} kb={len(data['kb'])} lowband={len(data['lowband'])} -> {p}")
