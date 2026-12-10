"""Rule-based model router: first matching rule wins (rules live in config.yaml)."""
from __future__ import annotations

from .config import get_config


def pick(band: str, predictions: dict) -> tuple[str | None, str]:
    r = get_config()["llm"]["routing"]
    if band == "low":
        return None, "gate_low_no_llm"
    prio = predictions["priority"]["top"]
    if prio in r["pro_if_priority"]:
        return r["pro_model"], f"predicted_{prio}"
    if predictions.get("p1p2_prob", 0.0) > r["pro_if_p1p2_prob_above"]:
        return r["pro_model"], f"p1p2_prob_{predictions['p1p2_prob']:.2f}"
    if band in r["pro_if_confidence"]:
        return r["pro_model"], f"confidence_{band}"
    return r["default"], "routine_p3p4_high_confidence"
