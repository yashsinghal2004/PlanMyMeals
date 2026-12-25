"""Calibrated retrieval-confidence model: P(candidate is the food the user meant).

A small L2-regularised logistic regression (NumPy, Newton/IRLS) over retrieval features. It is *advisory*: the
hand-tuned, eval-gated `resolve()` rules still make the ask-vs-guess decision (the safe path for nutrition data);
this model gives a calibrated probability that is exported as a metric, monitored for drift, and available for
future threshold learning. It is trained on the labelled retrieval set, evaluated out-of-fold, and versioned.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from planmymeals.retrieval.hybrid import SearchHit

FEATURES = ("fuzzy", "coverage", "strict", "rel_score", "rank", "second_gap")
PACKAGED_MODEL = Path(__file__).resolve().parent.parent / "data" / "confidence_model.json"


def feature_matrix(hits: Sequence[SearchHit]) -> np.ndarray:
    """One row per hit, in rank order. Query-relative so it is stable whether or not dense retrieval is on."""
    if not hits:
        return np.zeros((0, len(FEATURES)))
    top = hits[0].score or 1e-9
    second_gap = (hits[0].score - hits[1].score) / top if len(hits) > 1 else 1.0
    rows = [
        [h.fuzzy / 100, h.coverage, h.strict / 100, h.score / top, min(i, 5) / 5, second_gap]
        for i, h in enumerate(hits)
    ]
    return np.asarray(rows, dtype=float)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass(frozen=True)
class ConfidenceModel:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        return _sigmoid(((x - self.mean) / self.std) @ self.weights + self.bias)

    def score_hits(self, hits: Sequence[SearchHit]) -> list[float]:
        return [float(p) for p in self.predict(feature_matrix(hits))]

    def to_json(self) -> dict:
        return {
            "type": "logistic_regression",
            "features": list(FEATURES),
            "weights": np.round(self.weights, 8).tolist(),
            "bias": round(self.bias, 8),
            "mean": np.round(self.mean, 8).tolist(),
            "std": np.round(self.std, 8).tolist(),
        }

    @classmethod
    def from_json(cls, data: dict) -> ConfidenceModel:
        if tuple(data["features"]) != FEATURES:
            raise ValueError("confidence model was trained on a different feature set; retrain it")
        return cls(
            weights=np.asarray(data["weights"], dtype=float),
            bias=float(data["bias"]),
            mean=np.asarray(data["mean"], dtype=float),
            std=np.asarray(data["std"], dtype=float),
        )

    @classmethod
    def load(cls, path: Path | None = None) -> ConfidenceModel | None:
        path = path or PACKAGED_MODEL
        if not path.exists():
            return None
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> ConfidenceModel:
    """Newton's method for L2-regularised logistic regression on standardised features (deterministic: no RNG)."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    z = (x - mean) / std
    n, d = z.shape
    design = np.hstack([z, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.eye(d + 1) * l2
    reg[-1, -1] = 0.0  # never penalise the intercept
    yf = y.astype(float)
    for _ in range(iters):
        p = _sigmoid(design @ w)
        grad = design.T @ (p - yf) + reg @ w
        hess = (design * (p * (1 - p))[:, None]).T @ design + reg + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return ConfidenceModel(weights=w[:-1], bias=float(w[-1]), mean=mean, std=std)


def cross_val_predict(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5, seed: int = 7) -> np.ndarray:
    """Out-of-fold probabilities, splitting by *query* so candidates of one query never leak across folds."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    out = np.zeros(len(y))
    for k in range(folds):
        held = np.isin(groups, uniq[k::folds])
        model = fit(x[~held], y[~held])
        out[held] = model.predict(x[held])
    return out
