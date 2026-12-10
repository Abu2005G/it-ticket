"""Duplicate detector: near-duplicates of OPEN tickets (high rerank score, same service, recent window)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .config import get_config
from .filters import Filters


def find(retriever, query: str, service: str, access_level: int, exclude_id: str | None = None, now: datetime | None = None) -> list[dict]:
    cfg = get_config()["duplicates"]
    now = now or datetime.now(timezone.utc)
    f = Filters(kinds=("ticket",), status="open", access_level=access_level,
                date_from=(now - timedelta(days=cfg["window_days"])).isoformat(),
                exclude_ids=(exclude_id,) if exclude_id else ())
    out = []
    for h in retriever.search(query, f, top_k=5):
        same_service = (not cfg["require_same_service"]) or (service and h.affected_service == service)
        if h.rerank >= cfg["min_rerank"] and same_service:
            out.append({"ticket_id": h.ref_id, "title": h.title, "rerank": round(h.rerank, 3), "affected_service": h.affected_service})
    return out
