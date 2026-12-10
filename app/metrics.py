"""FR-06 / FR-09: MTTR (assisted vs manual) and feedback trend, straight from SQLite timestamps."""
from __future__ import annotations

import numpy as np

from .db import rows


def _stats(hours: list[float]) -> dict:
    if not hours:
        return {"n": 0, "mean_h": None, "median_h": None, "p90_h": None}
    a = np.array(hours)
    return {"n": len(a), "mean_h": round(float(a.mean()), 2), "median_h": round(float(np.median(a)), 2), "p90_h": round(float(np.percentile(a, 90)), 2)}


def mttr(con, date_from: str | None = None, date_to: str | None = None, category: str | None = None) -> dict:
    sql = ("SELECT handled_with_assistant AS a, (julianday(resolved_at) - julianday(created_at)) * 24 AS h FROM tickets "
           "WHERE resolved_at IS NOT NULL AND created_at IS NOT NULL")
    args: list = []
    if date_from:
        sql += " AND created_at >= ?"; args.append(date_from)
    if date_to:
        sql += " AND created_at <= ?"; args.append(date_to + ("T23:59:59Z" if len(date_to) <= 10 else ""))
    if category:
        sql += " AND category = ?"; args.append(category)
    r = rows(con, sql, args)
    assisted = _stats([x["h"] for x in r if x["a"]])
    manual = _stats([x["h"] for x in r if not x["a"]])
    red = None
    if assisted["mean_h"] and manual["mean_h"]:
        red = round(100 * (1 - assisted["mean_h"] / manual["mean_h"]), 1)
    return {"assisted": assisted, "manual": manual, "mean_reduction_pct": red,
            "note": "Assisted/manual split reflects handled_with_assistant; in the prototype this is a replay simulation, not live measurement."}


def feedback_trend(con) -> list[dict]:
    return rows(con, "SELECT strftime('%Y-%W', created_at) AS week, COUNT(*) AS n, "
                     "ROUND(AVG(verdict='useful'), 3) AS useful_share FROM feedback GROUP BY week ORDER BY week")


def feedback_summary(con) -> dict:
    r = rows(con, "SELECT target_type, verdict, COUNT(*) AS n FROM feedback GROUP BY target_type, verdict")
    runs = con.execute("SELECT COUNT(*) FROM analysis_runs").fetchone()[0]
    fb_runs = con.execute("SELECT COUNT(DISTINCT run_id) FROM feedback").fetchone()[0]
    return {"counts": r, "runs": runs, "feedback_rate": round(fb_runs / runs, 3) if runs else 0.0}
