"""FastAPI backend. The Streamlit console calls exactly these endpoints, as an ITSM tool would."""
from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from . import metrics
from .db import rows
from .pipeline import AccessError, Assistant

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["a"] = state.get("a") or Assistant()
    yield


app = FastAPI(title="IT Ticket Resolution Assistant", lifespan=lifespan)


def A() -> Assistant:
    return state["a"]


class AnalyzeIn(BaseModel):
    title: str
    description: str
    analyst_id: str
    application: str = ""
    affected_service: str = ""
    environment: str = ""
    ticket_id: str | None = None
    filters: dict | None = None


class FeedbackIn(BaseModel):
    run_id: str
    target_type: str
    target_id: str
    verdict: str
    comment: str = ""
    reviewer: str = ""


class ResolveIn(BaseModel):
    recommendation_used: bool
    resolution_notes: str | None = None
    resolved_at: str | None = None
    labels: dict | None = None


@app.exception_handler(AccessError)
async def _access(_, e):
    return JSONResponse({"detail": str(e)}, status_code=403)


@app.get("/health")
def health():
    return {"ok": True, "docs": A().con.execute("SELECT COUNT(*) FROM docs").fetchone()[0], "embedder": A().embedder.name}


@app.post("/analyze")  # FR-01..FR-05
def analyze(b: AnalyzeIn):
    return A().analyze(b.title, b.description, b.analyst_id, b.application, b.affected_service, b.environment, b.ticket_id, user_filters=b.filters)


@app.get("/search")  # FR-02, FR-07
def search(q: str, analyst_id: str, application: str | None = None, category: str | None = None, status: str | None = None,
           assignment_group: str | None = None, environment: str | None = None, date_from: str | None = None, date_to: str | None = None):
    return A().search(q, analyst_id, application=application, category=category, status=status, assignment_group=assignment_group,
                      environment=environment, date_from=date_from, date_to=date_to)


@app.post("/feedback")  # FR-06
def feedback(b: FeedbackIn):
    try:
        return {"feedback_id": A().add_feedback(b.run_id, b.target_type, b.target_id, b.verdict, b.comment, b.reviewer)}
    except KeyError:
        raise HTTPException(404, "unknown run")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/tickets/{ticket_id}/resolve")  # FR-09
def resolve(ticket_id: str, b: ResolveIn):
    try:
        return A().resolve(ticket_id, b.recommendation_used, b.resolution_notes, b.resolved_at, b.labels)
    except KeyError:
        raise HTTPException(404, "unknown ticket")


@app.get("/runs/{run_id}")  # FR-08
def run(run_id: str):
    try:
        return A().get_run(run_id)
    except KeyError:
        raise HTTPException(404, "unknown run")


@app.get("/metrics/mttr")  # FR-09
def mttr(date_from: str | None = None, date_to: str | None = None, category: str | None = None):
    return metrics.mttr(A().con, date_from, date_to, category)


@app.get("/metrics/feedback")  # FR-06
def fb_metrics():
    return {"summary": metrics.feedback_summary(A().con), "trend": metrics.feedback_trend(A().con)}


@app.get("/meta")
def meta():
    from .taxonomy import categories, priorities, taxonomy
    con = A().con
    return {"categories": categories(), "priorities": priorities(), "priority_definitions": taxonomy()["priorities"],
            "users": list(A().cfg["users"]),
            "applications": [r[0] for r in con.execute("SELECT DISTINCT application FROM docs WHERE application<>'' ORDER BY 1")],
            "groups": [r[0] for r in con.execute("SELECT DISTINCT assignment_group FROM docs WHERE assignment_group<>'' ORDER BY 1")]}


@app.get("/export")  # FR-08, access-filtered
def export(analyst_id: str, fmt: str = Query("json", pattern="^(json|csv)$"), date_from: str | None = None, date_to: str | None = None):
    lvl = A().user(analyst_id)["access_level"]
    sql = ("SELECT r.*, t.access_level AS ticket_access FROM analysis_runs r JOIN tickets t ON t.id=r.ticket_id WHERE t.access_level <= ?")
    args: list = [lvl]
    if date_from:
        sql += " AND r.recommended_at >= ?"; args.append(date_from)
    if date_to:
        sql += " AND r.recommended_at <= ?"; args.append(date_to)
    data = rows(A().con, sql, args)
    for d in data:
        d["feedback"] = rows(A().con, "SELECT target_type,target_id,verdict,comment,reviewer,created_at FROM feedback WHERE run_id=?", (d["id"],))
    if fmt == "json":
        return JSONResponse(data)
    buf = io.StringIO()
    if data:
        w = csv.DictWriter(buf, fieldnames=list(data[0]))
        w.writeheader()
        for d in data:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()})
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")
