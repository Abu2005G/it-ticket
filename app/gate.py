"""Rule-based confidence gate, applied before the LLM (evidence strength) and after it (citation pass rate)."""
from __future__ import annotations

import json
from collections import Counter

from . import config
from .config import get_config

ORDER = ["low", "medium", "high"]


def thresholds() -> dict:
    t = json.loads(json.dumps(get_config()["gate"]))
    p = config.path("gate_thresholds")
    if p.exists():  # written by scripts/tune_gate.py
        t.update(json.loads(p.read_text()))
    return t


def agreement(hits: list[dict], predicted_category: str, n: int = 3) -> float:
    """Share of the top-n evidence items whose category matches the predicted one, weighted by agreement among themselves."""
    top = [h for h in hits[:n] if h.get("category")]
    if not top:
        return 0.0
    cats = Counter(h["category"] for h in top)
    majority, count = cats.most_common(1)[0]
    return (count / len(top)) if majority == predicted_category else 0.5 * count / len(top)


def band_from(cat_prob: float, top_rerank: float, agree: float, th: dict, has_hits: bool = True) -> str:
    h, lo = th["high"], th["low"]
    if not has_hits or top_rerank < lo["rerank"] or cat_prob < lo["cat_prob"] or agree < lo["agreement"]:
        return "low"
    if cat_prob >= h["cat_prob"] and top_rerank >= h["rerank"] and agree >= h["agreement"]:
        return "high"
    return "medium"


def score(predictions: dict, hits: list[dict], th: dict | None = None) -> dict:
    """Pre-LLM gate. Returns the band and every input so the decision is auditable and replayable."""
    th = th or thresholds()
    cat_prob = predictions["category"]["prob"]
    top_rerank = hits[0]["rerank"] if hits else 0.0
    agree = agreement(hits, predictions["category"]["top"])
    band = band_from(cat_prob, top_rerank, agree, th, bool(hits))
    return {"band": band, "cat_prob": round(cat_prob, 4), "top_rerank": round(top_rerank, 4), "agreement": round(agree, 4),
            "has_hits": bool(hits), "thresholds": th}


def after_generation(detail: dict, citation_pass_rate: float, steps_left: int) -> dict:
    """Post-LLM gate: weak citation support downgrades or escalates."""
    th = detail["thresholds"]
    band = detail["band"]
    if steps_left == 0 or citation_pass_rate < th["citation_low_below"]:
        band = "low"
    elif citation_pass_rate < th["citation_downgrade_below"] and band == "high":
        band = "medium"
    return {**detail, "band": band, "citation_pass_rate": round(citation_pass_rate, 4), "band_before_llm": detail["band"]}


def clarifying_question(n: dict) -> str:
    missing = []
    if not n.get("error_codes"):
        missing.append("the exact error message or code")
    if not n.get("application"):
        missing.append("which application or service is affected")
    missing.append("when it started and what changed just before")
    return "Could you confirm " + ", ".join(missing[:-1]) + (" and " if len(missing) > 1 else "") + missing[-1] + "?"
