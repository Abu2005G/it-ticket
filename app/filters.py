"""One filter spec, translated to both SQLite (FTS side) and ChromaDB (vector side) so FR-07 filters hit both indexes."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def _ts(d: str | None, end: bool = False) -> int | None:
    if not d:
        return None
    dt = datetime.fromisoformat(d.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ts = int(dt.timestamp())
    return ts + 86399 if end and len(d) <= 10 else ts


@dataclass
class Filters:
    application: str | None = None
    category: str | None = None
    status: str | None = None          # ticket status; KB chunks are always 'approved'
    assignment_group: str | None = None
    environment: str | None = None     # tickets only (KB articles are environment-agnostic)
    date_from: str | None = None
    date_to: str | None = None
    kinds: tuple = ("ticket", "kb")
    access_level: int = 1
    # scope helpers
    only_resolved_tickets: bool = False  # evidence for resolutions: resolved tickets + approved KB only
    exclude_ids: tuple = field(default_factory=tuple)

    def _clauses(self, kind: str) -> list[tuple[str, str, object]]:
        c = [("kind", "=", kind), ("access_level", "<=", int(self.access_level))]
        for col in ("application", "category"):
            if getattr(self, col):
                c.append((col, "=", getattr(self, col)))
        if self.assignment_group:
            c.append(("assignment_group", "=", self.assignment_group))
        lo, hi = _ts(self.date_from), _ts(self.date_to, end=True)
        if lo is not None:
            c.append(("created_ts", ">=", lo))
        if hi is not None:
            c.append(("created_ts", "<=", hi))
        if kind == "ticket":
            if self.environment:
                c.append(("environment", "=", self.environment))
            status = self.status or ("resolved" if self.only_resolved_tickets else None)
            if status:
                c.append(("status", "=", status))
        elif self.status and self.status != "approved":
            c.append(("kind", "=", "__none__"))  # KB has no such status -> excludes KB
        return c

    def _kinds(self):
        return [k for k in self.kinds if k in ("ticket", "kb")]

    def to_sql(self) -> tuple[str, list]:
        parts, params = [], []
        for k in self._kinds():
            cl = self._clauses(k)
            parts.append("(" + " AND ".join(f"d.{col} {op} ?" for col, op, _ in cl) + ")")
            params += [v for _, _, v in cl]
        sql = "(" + " OR ".join(parts) + ")" if parts else "0"
        if self.exclude_ids:
            sql += f" AND d.ref_id NOT IN ({','.join('?' * len(self.exclude_ids))})"
            params += list(self.exclude_ids)
        return sql, params

    def to_chroma(self) -> dict | None:
        ops = {"=": "$eq", "<=": "$lte", ">=": "$gte"}
        per_kind = []
        for k in self._kinds():
            cl = [{col: {ops[op]: v}} for col, op, v in self._clauses(k)]
            per_kind.append({"$and": cl} if len(cl) > 1 else cl[0])
        if not per_kind:
            return {"kind": {"$eq": "__none__"}}
        where = per_kind[0] if len(per_kind) == 1 else {"$or": per_kind}
        if self.exclude_ids:
            ex = {"ref_id": {"$nin": list(self.exclude_ids)}}
            where = {"$and": [where, ex]}
        return where
