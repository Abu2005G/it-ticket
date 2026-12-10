"""LLM client: DeepSeek via the OpenAI-compatible SDK, retry + backoff, local Ollama fallback, Pydantic-validated JSON."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from . import config

log = logging.getLogger(__name__)
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are an IT support resolution assistant. You recommend fixes to a human analyst; you never act on systems.
Rules:
1. Use ONLY the numbered evidence items provided (resolved tickets and approved KB articles). Do not use outside knowledge.
2. Every step must cite one or more evidence ids exactly as shown in brackets, e.g. ["T-10422", "KB-118"], and must restate what the cited excerpt says.
3. If the evidence conflicts or does not cover the problem, return no paths and set clarifying_question or escalate_to instead of guessing.
4. Return 1 to 3 resolution paths ranked best first. Respond with a single JSON object and nothing else:
{"confidence": "high|medium|low",
 "paths": [{"title": str, "steps": [{"text": str, "evidence": [str]}], "why": str}],
 "escalate_to": str|null, "clarifying_question": str|null}"""

TIEBREAK_SYSTEM = 'Pick the single best label for the IT ticket from the allowed list. Respond with JSON: {"label": "<one of the allowed labels>"}.'


class Step(BaseModel):
    text: str
    evidence: list[str] = Field(min_length=1)


class Path(BaseModel):
    title: str
    steps: list[Step] = Field(min_length=1)
    why: str = ""


class Resolution(BaseModel):
    confidence: str = "medium"
    paths: list[Path] = Field(default_factory=list, max_length=3)
    escalate_to: str | None = None
    clarifying_question: str | None = None


class LLMUnavailable(Exception):
    pass


class LLMOutputInvalid(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    model_version: str  # "api" or "fallback"


def build_user_prompt(masked_ticket: str, evidence: list[dict]) -> str:
    # evidence goes AFTER the fixed system prompt so DeepSeek's prefix cache can reuse the system tokens
    ev = "\n\n".join(f"[{e['ref_id']}] ({e['kind']}) {e['title']}\n{e['excerpt']}" for e in evidence)
    return f"EVIDENCE:\n{ev}\n\nTICKET (PII masked):\n{masked_ticket}\n\nReturn the JSON object now."


class LLMClient:
    def __init__(self):
        self.cfg = config.get_config()["llm"]
        self._api = self._fb = None

    def _client(self, fallback: bool = False):
        from openai import OpenAI
        if fallback:
            self._fb = self._fb or OpenAI(base_url=self.cfg["ollama_url"], api_key="ollama", timeout=60)
            return self._fb
        key = config.api_key()
        if not key:
            raise LLMUnavailable("DEEPSEEK_API_KEY not set")
        self._api = self._api or OpenAI(base_url=self.cfg["base_url"], api_key=key, timeout=self.cfg["timeout_s"])
        return self._api

    def _cost(self, model: str, tin: int, tout: int) -> float:
        p = self.cfg["prices_per_1m"].get(model)
        return round((tin * p["input"] + tout * p["output"]) / 1e6, 6) if p else 0.0

    def _call(self, client, model: str, system: str, user: str):
        return client.chat.completions.create(
            model=model, temperature=self.cfg["temperature"], response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])

    def generate(self, system: str, user: str, model: str) -> LLMResult:
        """API with retries + backoff, then local fallback, else LLMUnavailable. The key is never logged."""
        last = None
        for attempt in range(self.cfg["retries"] + 1):
            try:
                r = self._call(self._client(), model, system, user)
                u = r.usage
                return LLMResult(r.choices[0].message.content, model, u.prompt_tokens, u.completion_tokens,
                                 self._cost(model, u.prompt_tokens, u.completion_tokens), "api")
            except LLMUnavailable as e:
                last = e
                break  # no key: retrying will not help
            except Exception as e:
                last = e
                log.warning("LLM call failed (%s), attempt %d", type(e).__name__, attempt + 1)
                time.sleep(min(2 ** attempt, 4))
        fb = self.cfg.get("fallback", "")
        if fb.startswith("ollama/"):
            try:
                r = self._call(self._client(fallback=True), fb.split("/", 1)[1], system, user)
                u = r.usage
                return LLMResult(r.choices[0].message.content, fb, u.prompt_tokens if u else 0, u.completion_tokens if u else 0, 0.0, "fallback")
            except Exception as e:
                log.warning("Ollama fallback failed (%s)", type(e).__name__)
        raise LLMUnavailable(str(last))

    def resolve(self, masked_ticket: str, evidence: list[dict], model: str) -> tuple[Resolution, LLMResult, str]:
        prompt = build_user_prompt(masked_ticket, evidence)
        res = self.generate(SYSTEM_PROMPT, prompt, model)
        try:
            return Resolution.model_validate(json.loads(res.text)), res, prompt
        except (json.JSONDecodeError, ValidationError) as e:
            raise LLMOutputInvalid(str(e)[:300]) from e

    def tiebreak(self, text: str, allowed: list[str]) -> str | None:
        """Classification tie-breaker on Flash, constrained to taxonomy labels."""
        try:
            r = self.generate(TIEBREAK_SYSTEM, f"Allowed labels: {allowed}\nTicket: {text}", self.cfg["routing"]["default"])
            label = json.loads(r.text).get("label")
            return label if label in allowed else None
        except Exception:
            return None
