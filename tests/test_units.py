from app import citations, gate, ingest, router
from app.filters import Filters
from app.retriever import fts_query


def test_pii_masked_error_codes_kept():
    t = "Hi, this is Priya Nair. Contact priya@acme.com or 555-201-3344 from 10.1.2.3 on LAP-1234-A, emp E123456. Error AADSTS50076 and 0x80070005."
    m = ingest.mask_pii(t, use_presidio=False)
    for leak in ("priya@acme.com", "555-201-3344", "10.1.2.3", "LAP-1234-A", "E123456", "Priya"):
        assert leak not in m
    assert "AADSTS50076" in m and "0x80070005" in m


def test_split_description_and_codes():
    n = ingest.normalise("Login loop", "The page reloads. I cleared the cache. Error AADSTS50076 appears.")
    assert "AADSTS50076" in n["error_codes"]
    assert "cleared the cache" in n["steps_tried"] and "reloads" in n["symptoms"]


def test_fts_query_quotes_tokens():
    q = fts_query("Cannot sign in to Outlook: ERR_CONNECTION_RESET 0x800CCC0E")
    assert '"err_connection_reset"' in q and '"0x800ccc0e"' in q and '"to"' not in q


def test_filters_translate_to_both_indexes():
    f = Filters(category="email", environment="prod", access_level=2, only_resolved_tickets=True)
    sql, params = f.to_sql()
    assert "d.access_level <= ?" in sql and 2 in params and "resolved" in params
    w = f.to_chroma()
    assert "$or" in w and any("$lte" in str(x) for x in w["$or"])  # access filter present for tickets and KB
    assert Filters(kinds=("ticket",)).to_chroma()["$and"]


def test_gate_bands():
    th = {"high": {"cat_prob": .8, "rerank": .7, "agreement": .67}, "low": {"cat_prob": .45, "rerank": .3, "agreement": .34}}
    assert gate.band_from(.9, .9, 1.0, th) == "high"
    assert gate.band_from(.6, .9, 1.0, th) == "medium"
    assert gate.band_from(.9, .1, 1.0, th) == "low"
    assert gate.band_from(.9, .9, 1.0, th, has_hits=False) == "low"
    d = {"band": "high", "thresholds": {**th, "citation_low_below": .5, "citation_downgrade_below": .8}}
    assert gate.after_generation(d, .7, 2)["band"] == "medium"
    assert gate.after_generation(d, .3, 1)["band"] == "low"
    assert gate.after_generation(d, 1.0, 0)["band"] == "low"


def test_router_rules():
    p = lambda pr, p12=0.0: {"priority": {"top": pr}, "p1p2_prob": p12}
    assert router.pick("low", p("P3"))[0] is None
    assert router.pick("high", p("P1"))[0] == "deepseek-v4-pro"
    assert router.pick("high", p("P3", 0.4))[0] == "deepseek-v4-pro"   # P3 top label but P1/P2 prob above 0.30
    assert router.pick("medium", p("P3"))[0] == "deepseek-v4-pro"
    assert router.pick("high", p("P4"))[0] == "deepseek-flash"


def test_citation_check_drops_unsupported_and_unknown():
    ev = {"T-1": "Clear the cached Azure AD token with dsregcmd and re-register MFA; sign-in worked."}
    rec = {"paths": [{"title": "a", "why": "", "steps": [
        {"text": "Clear the cached Azure token and re-register MFA", "evidence": ["T-1"]},
        {"text": "Replace the motherboard", "evidence": ["T-1"]},
        {"text": "Clear the cached Azure token", "evidence": ["T-999"]}]}]}
    out, rate, dropped = citations.check(rec, ev)
    assert len(out["paths"][0]["steps"]) == 1 and len(dropped) == 2 and abs(rate - 1 / 3) < 1e-9
