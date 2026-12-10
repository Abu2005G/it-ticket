"""Streamlit analyst console. Talks to the FastAPI backend only (same endpoints an ITSM tool would call)."""
import os

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("TICKET_API", "http://localhost:8000")
st.set_page_config(page_title="IT Ticket Assistant", layout="wide")


def call(method, path, **kw):
    try:
        r = httpx.request(method, API + path, timeout=90, **kw)
        if r.status_code >= 400:
            st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
            return None
        return r.json()
    except Exception as e:
        st.error(f"API not reachable at {API}: {e}")
        return None


meta = call("GET", "/meta") or {"users": ["alice"], "applications": [], "groups": [], "categories": []}
analyst = st.sidebar.selectbox("Analyst", meta["users"])
page = st.sidebar.radio("Page", ["Analyse", "Search", "Audit", "MTTR & feedback"])
BAND = {"high": "🟢 High", "medium": "🟡 Medium", "low": "🔴 Low"}


def feedback_buttons(run_id, target_type, target_id, key):
    cols = st.columns(3)
    for c, v in zip(cols, ("useful", "incorrect", "unresolved")):
        if c.button(v.capitalize(), key=f"{key}-{v}"):
            if call("POST", "/feedback", json=dict(run_id=run_id, target_type=target_type, target_id=target_id, verdict=v, reviewer=analyst)):
                c.success("saved")


if page == "Analyse":
    st.title("Analyse a ticket")
    with st.form("t"):
        title = st.text_input("Title")
        desc = st.text_area("Description", height=140)
        c1, c2, c3 = st.columns(3)
        app_ = c1.text_input("Application")
        svc = c2.text_input("Affected service")
        env = c3.selectbox("Environment", ["", "prod", "test", "dev"])
        go = st.form_submit_button("Analyse")
    if go and title:
        with st.spinner("Classifying, retrieving, reasoning..."):
            st.session_state["res"] = call("POST", "/analyze", json=dict(title=title, description=desc, analyst_id=analyst, application=app_, affected_service=svc, environment=env))
    res = st.session_state.get("res")
    if res:
        st.subheader(f"{BAND[res['confidence_band']]} confidence · run `{res['run_id']}` · ticket `{res['ticket_id']}`")
        st.caption(f"model: {res['llm_model']} ({res['routing_reason']}) · {res['latency_ms']} ms · ${res['cost_usd']:.4f}")
        cols = st.columns(4)
        for c, lab in zip(cols, ("category", "subcategory", "priority", "intent")):
            p = res["predictions"][lab]
            c.metric(lab, p["top"], f"{p['prob']:.0%} (next: {p['runner_up']} {p['runner_up_prob']:.0%})", delta_color="off")
        for d in res["duplicates"]:
            st.warning(f"Possible duplicate of open ticket **{d['ticket_id']}**: {d['title']} (score {d['rerank']})")
        if res["escalation"]:
            e = res["escalation"]
            st.error(f"No generated fix ({e['reason']}). Route to **{e['to']}**. Ask: {e['clarifying_question']}")
        rec = res["resolution"]
        if rec:
            for i, p in enumerate(rec["paths"], 1):
                st.markdown(f"### Path {i}: {p['title']}")
                for s in p["steps"]:
                    st.markdown(f"- {s['text']}  `{', '.join(s['evidence'])}`")
                st.caption(p.get("why", ""))
            st.write("Is this recommendation useful?")
            feedback_buttons(res["run_id"], "recommendation", res["run_id"], "rec")
        if res["dropped_steps"]:
            with st.expander(f"{len(res['dropped_steps'])} step(s) dropped by the citation check"):
                st.json(res["dropped_steps"])
        st.markdown("#### Evidence")
        for h in res["matches"]:
            with st.expander(f"{h['ref_id']} · {h['title']} · rerank {h['rerank']:.2f}"):
                st.write(f"{h['kind']} · {h['application']} · {h['category']} · {h['status']}")
                st.code(h["excerpt"], language=None)
                feedback_buttons(res["run_id"], "match", h["ref_id"], "m" + h["ref_id"])
        st.markdown("#### Close the ticket")
        used = st.checkbox("Recommendation was used")
        notes = st.text_area("Resolution notes")
        if st.button("Resolve ticket") and call("POST", f"/tickets/{res['ticket_id']}/resolve", json=dict(recommendation_used=used, resolution_notes=notes or None)):
            st.success("Resolved and indexed as evidence.")

elif page == "Search":
    st.title("Search tickets and KB")
    q = st.text_input("Query")
    c = st.columns(6)
    f = dict(application=c[0].selectbox("Application", [""] + meta["applications"]), category=c[1].selectbox("Category", [""] + meta["categories"]),
             status=c[2].selectbox("Status", ["", "resolved", "open"]), assignment_group=c[3].selectbox("Group", [""] + meta["groups"]),
             environment=c[4].selectbox("Env", ["", "prod", "test", "dev"]))
    rng = c[5].date_input("Created between", value=())
    if len(rng) == 2:
        f["date_from"], f["date_to"] = str(rng[0]), str(rng[1])
    if q:
        rows = call("GET", "/search", params={"q": q, "analyst_id": analyst, **{k: v for k, v in f.items() if v}})
        if rows:
            st.dataframe(pd.DataFrame(rows)[["ref_id", "kind", "title", "application", "category", "status", "assignment_group", "rerank"]], use_container_width=True)

elif page == "Audit":
    st.title("Audit record (FR-08)")
    rid = st.text_input("Run id", value=(st.session_state.get("res") or {}).get("run_id", ""))
    if rid and (r := call("GET", f"/runs/{rid}")):
        st.write("Replay check:", r["replay_check"])
        st.json(r)
    st.markdown(f"[Export JSON]({API}/export?analyst_id={analyst}&fmt=json) · [Export CSV]({API}/export?analyst_id={analyst}&fmt=csv)")

else:
    st.title("MTTR and feedback")
    m = call("GET", "/metrics/mttr")
    if m:
        a, b = m["assisted"], m["manual"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean reduction", f"{m['mean_reduction_pct']}%" if m["mean_reduction_pct"] is not None else "n/a")
        c2.metric("Mean h (assisted / manual)", f"{a['mean_h']} / {b['mean_h']}")
        c3.metric("Median h", f"{a['median_h']} / {b['median_h']}")
        c4.metric("P90 h", f"{a['p90_h']} / {b['p90_h']}")
        st.caption(m["note"])
    fb = call("GET", "/metrics/feedback")
    if fb:
        st.write(f"Feedback rate: {fb['summary']['feedback_rate']:.0%} of {fb['summary']['runs']} runs")
        if fb["trend"]:
            st.line_chart(pd.DataFrame(fb["trend"]).set_index("week")["useful_share"])
