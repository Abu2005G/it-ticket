"""Ingestion: clean text, split into symptoms / error codes / steps tried, mask PII."""
from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# order matters: most specific first
PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("PHONE", re.compile(r"(?<![\w.])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)")),
    ("HOST", re.compile(r"\b(?:(?:LAP|DSK|SRV|WS|PC)-[A-Z0-9-]{3,}|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:corp|local|internal|lan)\b)", re.I)),
    ("EMP_ID", re.compile(r"\b(?:EMP|E)-?\d{5,7}\b")),
]
NAME_CUE = re.compile(
    r"((?:\bthis is|\bI am|\bI'm|\bmy name is|\bregards,?|\bthanks,?|\bcheers,?|\bfrom|\breported by|\bhi,? i'm)\s+)"
    r"([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
ERROR_CODE = re.compile(
    r"\b(?:0x[0-9A-Fa-f]{4,8}|[A-Z]{3,}[A-Z]*\d{3,}|[A-Z]{2,}(?:_[A-Z0-9]+){1,}|(?:Event ID|HTTP|Error|error code)\s*:?\s*\d{3,5})\b")
STEP_CUE = re.compile(r"\b(tried|already|restarted|rebooted|reinstalled|cleared|reset|didn't help|did not help|no luck|still)\b", re.I)

_presidio = None
_presidio_tried = False


def _get_presidio():
    """Optional NER layer for person names. Needs a spaCy model; silently skipped if absent."""
    global _presidio, _presidio_tried
    if _presidio_tried:
        return _presidio
    _presidio_tried = True
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine()
        _presidio = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    except Exception as e:  # missing model or package
        log.warning("Presidio NER unavailable (%s); using regex-only masking", type(e).__name__)
    return _presidio


def mask_pii(text: str, use_presidio: bool = True) -> str:
    if not text:
        return ""
    for label, rx in PII_PATTERNS:
        text = rx.sub(f"<{label}>", text)
    text = NAME_CUE.sub(lambda m: m.group(1) + "<PERSON>", text)
    eng = _get_presidio() if use_presidio else None
    if eng:
        res = [r for r in eng.analyze(text=text, language="en", entities=["PERSON"]) if r.score >= 0.6]
        for r in sorted(res, key=lambda r: r.start, reverse=True):
            text = text[:r.start] + "<PERSON>" + text[r.end:]
    return text


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>(?!\w)", lambda m: m.group(0) if re.fullmatch(r"<[A-Z_]+>", m.group(0)) else " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def extract_error_codes(text: str) -> list[str]:
    seen, out = set(), []
    for m in ERROR_CODE.findall(text or ""):
        m = re.sub(r"\s+", " ", m).strip()
        if m.lower() not in seen:
            seen.add(m.lower())
            out.append(m)
    return out


def split_description(description: str) -> dict:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", description) if s.strip()]
    steps = [s for s in sents if STEP_CUE.search(s)]
    symptoms = [s for s in sents if s not in steps]
    return {"symptoms": " ".join(symptoms), "steps_tried": " ".join(steps)}


def normalise(title: str, description: str, **meta) -> dict:
    """Return masked, structured ticket fields. Raw text is never kept past this point."""
    title_m = mask_pii(clean(title))
    desc_m = mask_pii(clean(description))
    parts = split_description(desc_m)
    return {
        "title": title_m,
        "description": desc_m,
        "symptoms": parts["symptoms"],
        "steps_tried": parts["steps_tried"],
        "error_codes": extract_error_codes(f"{title_m} {desc_m}"),
        "application": meta.get("application") or "",
        "affected_service": meta.get("affected_service") or "",
        "environment": meta.get("environment") or "",
    }


def query_text(n: dict) -> str:
    """Single search string for a normalised ticket (matches how docs are indexed)."""
    return " ".join(filter(None, [n["title"], n["symptoms"] or n["description"],
                                  " ".join(n["error_codes"]), n["affected_service"], n["application"]]))
