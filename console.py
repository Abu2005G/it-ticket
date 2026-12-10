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
# Status colours always come with an icon and a text label (never colour alone).
BAND = {"high": ("High confidence", "green", ":material/check_circle:"),
        "medium": ("Medium confidence", "orange", ":material/error:"),
        "low": ("Low confidence", "red", ":material/cancel:")}
SEVERITY = {"P1": ("red", ":material/emergency:"), "P2": ("orange", ":material/priority_high:"),
            "P3": ("blue", ":material/info:"), "P4": ("gray", ":material/low_priority:")}
PRIO_DEF = meta.get("priority_definitions") or {}
ROUTING = {"gate_low_no_llm": "no LLM call: evidence too weak, escalated instead",
           "routine_p3p4_high_confidence": "routine ticket (P3/P4, high confidence) → fast model",
           "confidence_medium": "medium confidence → stronger model"}
ESC_REASON = {"low_confidence_evidence": "the evidence is not strong enough to recommend a fix",
              "llm_unavailable": "the LLM was unavailable, so no fix was written (matches below are still valid)"}


def sev_label(p):
    return f"{p} · {PRIO_DEF.get(p, '').split(' - ')[0] or p}"


def routing_text(reason):
    base, _, extra = reason.partition("+")
    if base.startswith("predicted_"):
        txt = f"predicted severity {base.split('_', 1)[1]} → stronger model"
    elif base.startswith("p1p2_prob_"):
        txt = f"{float(base.rsplit('_', 1)[1]):.0%} chance of P1/P2 → stronger model"
    else:
        txt = ROUTING.get(base, base)
    return txt + (" (fast model's answer failed the checks, retried on the stronger model)" if extra else "")


def feedback_widget(run_id, target_type, target_id, key, prompt):
    """Useful / incorrect / unresolved with an optional comment; remembers what was sent for this run."""
    done = st.session_state.setdefault("fb_done", {})
    k = f"{run_id}:{key}"
    if k in done:
        st.success(f"Feedback recorded: **{done[k]}**", icon=":material/task_alt:")
        return
    st.caption(prompt)
    comment = st.text_input("Comment", key=f"{k}-c", placeholder="Optional comment for the reviewer", label_visibility="collapsed")
    cols = st.columns(3)
    for c, (v, icon) in zip(cols, (("useful", ":material/thumb_up:"), ("incorrect", ":material/thumb_down:"), ("unresolved", ":material/help:"))):
        if c.button(v.capitalize(), key=f"{k}-{v}", icon=icon, width="stretch"):
            if call("POST", "/feedback", json=dict(run_id=run_id, target_type=target_type, target_id=target_id, verdict=v,
                                                   comment=comment, reviewer=analyst)):
                done[k] = v
                st.rerun()


def signal(name, value, lo, hi, what):
    if value >= hi:
        status = f"meets High (≥ {hi:.0%})"
    elif value >= lo:
        status = f"Medium range ({lo:.0%}–{hi:.0%})"
    else:
        status = f"below the Low cut-off ({lo:.0%}) → escalate"
    st.progress(min(max(float(value), 0.0), 1.0), text=f"**{name}: {value:.0%}** — {status}")
    st.caption(what)


def render_summary(res):
    pred, band = res["predictions"], res["confidence_band"]
    prio = pred["priority"]
    with st.container(border=True):
        c = st.columns(5)
        c[0].caption("Confidence")
        lab, col, icon = BAND[band]
        c[0].badge(lab, icon=icon, color=col)
        c[0].caption("can the evidence back a fix?")
        c[1].caption("Severity")
        sc, si = SEVERITY.get(prio["top"], ("gray", ":material/info:"))
        c[1].badge(sev_label(prio["top"]), icon=si, color=sc)
        c[1].caption(f"{prio['prob']:.0%} likely · P1/P2 chance {pred.get('p1p2_prob', 0):.0%}")
        c[2].caption("Category")
        c[2].markdown(f"**{pred['category']['top']}** / {pred['subcategory']['top']}")
        c[2].caption(f"{pred['category']['prob']:.0%} sure · intent: {pred['intent']['top']}")
        c[3].caption("Outcome")
        if res["resolution"]:
            n = len(res["resolution"]["paths"])
            c[3].markdown(f"**{n} resolution option{'s' * (n > 1)}**")
            c[3].caption(f"{sum(len(p['steps']) for p in res['resolution']['paths'])} steps, all cited")
        else:
            c[3].markdown(f"**Escalate → {(res['escalation'] or {}).get('to') or 'triage'}**")
            c[3].caption("no fix generated")
        c[4].caption("Model")
        c[4].markdown(f"**{res['llm_model'] or 'none'}**")
        c[4].caption(f"{res['latency_ms'] / 1000:.1f} s · ${res['cost_usd']:.4f}")
        st.caption(f"run `{res['run_id']}` · ticket `{res['ticket_id']}` · routing: {routing_text(res['routing_reason'])}")


def render_confidence(res):
    g, th = res["gate"], res["gate"]["thresholds"]
    signal("Category certainty", g["cat_prob"], th["low"]["cat_prob"], th["high"]["cat_prob"],
           "How sure the classifier is about the ticket's category.")
    signal("Best evidence match", g["top_rerank"], th["low"]["rerank"], th["high"]["rerank"],
           "Relevance of the closest resolved ticket or KB article (cross-encoder score).")
    signal("Evidence agreement", g["agreement"], th["low"]["agreement"], th["high"]["agreement"],
           "Share of the top 3 matches that belong to the predicted category.")
    if "citation_pass_rate" in g:
        signal("Citation support", g["citation_pass_rate"], th["citation_low_below"], th["citation_downgrade_below"],
               "Share of the LLM's steps that are actually backed by the evidence they cite (unsupported steps are dropped).")
    st.caption("Rule: **High** needs every signal at High; **any** signal below its Low cut-off → **Low** (no LLM, escalate); otherwise **Medium**.")
    before = g.get("band_before_llm")
    if before and before != res["confidence_band"]:
        st.info(f"The evidence gate said **{before}** before the LLM ran; the citation check moved it to **{res['confidence_band']}**.",
                icon=":material/swap_vert:")


def render_severity(res):
    pr = res["predictions"]["priority"]
    df = pd.DataFrame([{"Priority": p, "Meaning": PRIO_DEF.get(p, ""), "Probability": pr["probs"].get(p, 0.0)}
                       for p in sorted(pr["probs"])])
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Probability": st.column_config.ProgressColumn("Probability", min_value=0.0, max_value=1.0, format="percent")})
    st.caption(f"Predicted **{sev_label(pr['top'])}**. Severity steers the model choice: {routing_text(res['routing_reason'])}.")


def render_resolution(res):
    rec = res["resolution"]
    rank = {h["ref_id"]: i for i, h in enumerate(res["matches"], 1)}
    if not rec:
        e = res["escalation"] or {}
        with st.container(border=True):
            st.markdown(f"#### :material/forward_to_inbox: Escalate to **{e.get('to') or 'service desk triage'}**")
            st.write(f"No fix was generated because {ESC_REASON.get(e.get('reason'), e.get('reason', 'confidence is low'))}.")
            st.markdown("**Next steps for the analyst**")
            st.markdown(f"1. Ask the user: *{e.get('clarifying_question', 'Could you describe the problem in more detail?')}*\n"
                        f"2. Check the ranked matches below for anything relevant.\n"
                        f"3. Re-run the analysis with the extra detail, or hand over to **{e.get('to') or 'triage'}**.")
        feedback_widget(res["run_id"], "recommendation", res["run_id"], "rec", "Was escalating the right call?")
        return
    tabs = st.tabs([f"Option {i}" + (" · recommended" if i == 1 else "") for i in range(1, len(rec["paths"]) + 1)])
    for i, (tab, p) in enumerate(zip(tabs, rec["paths"]), 1):
        with tab:
            st.markdown(f"#### {p['title']}")
            done = 0
            for j, s in enumerate(p["steps"], 1):
                c1, c2 = st.columns([0.05, 0.95])
                ticked = c1.checkbox(f"Step {j} done", key=f"{res['run_id']}-p{i}-s{j}", label_visibility="collapsed")
                done += ticked
                c2.markdown(f"**Step {j}.** " + (f"~~{s['text']}~~" if ticked else s["text"]))
                cites = ", ".join(f"`{e}` (match #{rank[e]})" if e in rank else f"`{e}`" for e in s["evidence"])
                c2.caption(f"Source: {cites} · support {s.get('support', 0):.0%}")
            st.progress(done / len(p["steps"]), text=f"{done} of {len(p['steps'])} steps done")
            if p.get("why"):
                st.markdown(f"**Why this should work:** {p['why']}")
            feedback_widget(res["run_id"], "recommendation", f"{res['run_id']}:option{i}", f"opt{i}", f"Did option {i} resolve the issue?")
    if rec.get("clarifying_question"):
        st.info(f"The model also suggests asking: *{rec['clarifying_question']}*", icon=":material/help:")
    if res["dropped_steps"]:
        with st.expander(f"{len(res['dropped_steps'])} step(s) removed by the citation check (not backed by the evidence)"):
            for d in res["dropped_steps"]:
                st.markdown(f"- ~~{d['step']}~~ — cited {', '.join(d['evidence']) or 'nothing'}, support {d['support']:.0%}")


def render_ranking(res):
    cited = {e for p in (res["resolution"] or {}).get("paths", []) for s in p["steps"] for e in s["evidence"]}
    df = pd.DataFrame([{"#": i, "Source": h["ref_id"], "Type": "KB article" if h["kind"] == "kb" else "Ticket", "Title": h["title"],
                        "Category": h["category"], "Status": h["status"], "Relevance": h["rerank"],
                        "Keyword rank": h["bm25_rank"], "Semantic rank": h["vec_rank"], "Cited in fix": h["ref_id"] in cited}
                       for i, h in enumerate(res["matches"], 1)])
    if df.empty:
        st.info("No matching tickets or KB articles you are allowed to see.")
        return
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Relevance": st.column_config.ProgressColumn("Relevance", min_value=0.0, max_value=1.0, format="%.2f",
                                                     help="Cross-encoder relevance to this ticket (final ranking)"),
        "Keyword rank": st.column_config.NumberColumn(help="Rank in BM25 keyword search (blank = not in its top 50)"),
        "Semantic rank": st.column_config.NumberColumn(help="Rank in vector search (blank = not in its top 50)"),
        "Cited in fix": st.column_config.CheckboxColumn(help="Used as evidence by a resolution step")})
    st.caption("Keyword and semantic results are fused (reciprocal rank fusion), then re-ranked by relevance. Rate a match to improve future ranking.")
    for i, h in enumerate(res["matches"], 1):
        with st.expander(f"#{i} · {h['ref_id']} · {h['title']} · relevance {h['rerank']:.2f}"):
            st.caption(f"{'KB article' if h['kind'] == 'kb' else 'Ticket'} · {h['application'] or '-'} · {h['category'] or '-'} · {h['status']}"
                       + (f" · group {h['assignment_group']}" if h["assignment_group"] else ""))
            st.code(h["excerpt"], language=None, wrap_lines=True)
            feedback_widget(res["run_id"], "match", h["ref_id"], f"m-{h['ref_id']}", "Is this match relevant?")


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
        render_summary(res)
        for d in res["duplicates"]:
            st.warning(f"Possible duplicate of open ticket **{d['ticket_id']}**: {d['title']} (relevance {d['rerank']:.2f})", icon=":material/content_copy:")
        st.subheader("1 · How to resolve it" if res["resolution"] else "1 · What to do next")
        render_resolution(res)
        left, right = st.columns(2)
        with left:
            st.subheader("2 · Why this confidence")
            render_confidence(res)
        with right:
            st.subheader("3 · Severity")
            render_severity(res)
        st.subheader("4 · Ranked evidence")
        render_ranking(res)
        st.subheader("5 · Close the ticket")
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
            st.dataframe(pd.DataFrame(rows)[["ref_id", "kind", "title", "application", "category", "status", "assignment_group", "rerank"]], width="stretch")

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
        if fb["summary"]["counts"]:
            st.dataframe(pd.DataFrame(fb["summary"]["counts"]).pivot_table(index="target_type", columns="verdict", values="n", fill_value=0),
                         width="stretch")
        if fb["trend"]:
            st.line_chart(pd.DataFrame(fb["trend"]).set_index("week")["useful_share"])
