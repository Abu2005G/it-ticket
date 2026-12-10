"""Citation check: drop any step whose cited evidence does not exist or does not support it."""
from __future__ import annotations

import re

from .config import get_config
from .retriever import STOP

_W = re.compile(r"[a-z0-9_]{4,}")


def _stem(w: str) -> str:
    return re.sub(r"(ing|ed|es|s)$", "", w)


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _W.findall(text.lower()) if w not in STOP}


def support(step_text: str, excerpts: list[str]) -> float:
    sw = content_words(step_text)
    if not sw:
        return 0.0
    ew = set().union(*(content_words(e) for e in excerpts)) if excerpts else set()
    return len(sw & ew) / len(sw)


def check(recommendation: dict, evidence: dict[str, str]) -> tuple[dict, float, list[dict]]:
    """evidence: id -> excerpt. Returns (filtered recommendation, citation pass rate, dropped steps)."""
    min_support = get_config()["citations"]["min_support"]
    kept_paths, dropped, total, ok = [], [], 0, 0
    for p in recommendation.get("paths", []):
        steps = []
        for s in p["steps"]:
            total += 1
            cited = [e for e in s["evidence"] if e in evidence]
            sup = support(s["text"], [evidence[e] for e in cited]) if cited else 0.0
            if cited and sup >= min_support:
                ok += 1
                steps.append({**s, "evidence": cited, "support": round(sup, 2)})
            else:
                dropped.append({"path": p["title"], "step": s["text"], "evidence": s["evidence"], "support": round(sup, 2)})
        if steps:
            kept_paths.append({**p, "steps": steps})
    rate = ok / total if total else 0.0
    return {**recommendation, "paths": kept_paths}, rate, dropped
