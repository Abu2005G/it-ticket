"""Calibrated classifier per label (category, subcategory, priority, intent) on embeddings + metadata."""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from . import config
from .taxonomy import LABELS, subcategories


def _calibrated(X, y, seed=0):
    base = LogisticRegression(max_iter=2000, C=4.0)
    counts = np.unique(y, return_counts=True)[1]
    cv = int(min(3, counts.min()))
    if cv < 2:
        return base.fit(X, y)
    return CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(X, y)


class Classifier:
    def __init__(self):
        self.models: dict = {}
        self.enc: OneHotEncoder | None = None

    # features = embedding || one-hot(application, environment)
    def _X(self, emb: np.ndarray, meta: list[tuple[str, str]], fit=False) -> np.ndarray:
        if fit:
            self.enc = OneHotEncoder(handle_unknown="ignore").fit(meta)
        return np.hstack([emb, self.enc.transform(meta).toarray()])

    def fit(self, emb, meta, labels: dict[str, list[str]]):
        X = self._X(emb, meta, fit=True)
        for lab in LABELS:
            self.models[lab] = _calibrated(X, np.array(labels[lab]))
        return self

    def predict_proba(self, emb, meta) -> dict[str, tuple[list[str], np.ndarray]]:
        X = self._X(emb, meta)
        return {lab: (list(m.classes_), m.predict_proba(X)) for lab, m in self.models.items()}

    def predict(self, emb: np.ndarray, meta: list[tuple[str, str]]) -> list[dict]:
        """Per ticket: {label: {top, prob, runner_up, runner_up_prob, probs}}; subcategory constrained to the predicted category."""
        raw = self.predict_proba(emb, meta)
        out = []
        for i in range(len(emb)):
            row = {}
            for lab in LABELS:
                classes, P = raw[lab]
                p = P[i].copy()
                if lab == "subcategory":
                    allowed = set(subcategories(row["category"]["top"]))
                    mask = np.array([c in allowed for c in classes])
                    if mask.any():
                        p = p * mask
                        p = p / p.sum() if p.sum() > 0 else p
                order = np.argsort(-p)
                row[lab] = {"top": classes[order[0]], "prob": float(p[order[0]]),
                            "runner_up": classes[order[1]] if len(order) > 1 else None,
                            "runner_up_prob": float(p[order[1]]) if len(order) > 1 else 0.0,
                            "probs": {c: round(float(x), 4) for c, x in zip(classes, p)}}
            pr = row["priority"]["probs"]
            row["p1p2_prob"] = float(pr.get("P1", 0) + pr.get("P2", 0))
            out.append(row)
        return out

    def save(self, path=None):
        p = path or config.path("models") / "classifier.joblib"
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "enc": self.enc}, p)

    @classmethod
    def load(cls, path=None):
        p = path or config.path("models") / "classifier.joblib"
        d = joblib.load(p)
        c = cls()
        c.models, c.enc = d["models"], d["enc"]
        return c
