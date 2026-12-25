"""Drift detection: data drift, prediction/label drift and embedding drift against a stored reference.

* Continuous signals (retrieval match score, calibrated confidence): Population Stability Index over fixed bins.
* Categorical signals (resolve outcome mix, classified-intent mix): PSI over category proportions.
* Embedding drift: cosine distance between the centroid of reference query embeddings and recent ones.

PSI rule of thumb used throughout the industry: < 0.1 stable, 0.1-0.25 moderate shift (watch), > 0.25 significant.
All functions are pure NumPy so they are trivially unit-testable; storage lives in `monitoring/store.py`.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

EPS = 1e-4
FUZZY_BINS = np.linspace(0, 100, 11)  # match scores are 0-100
UNIT_BINS = np.linspace(0, 1, 11)  # probabilities
PACKAGED_BASELINE = Path(__file__).resolve().parent.parent / "data" / "drift_baseline.json"


def _psi_from_props(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def hist_props(values: Sequence[float], bins: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(np.clip(values, bins[0], bins[-1]), bins=bins)
    return counts / max(int(counts.sum()), 1)


def psi_continuous(reference: Sequence[float], current: Sequence[float], bins: np.ndarray) -> float:
    return _psi_from_props(hist_props(reference, bins), hist_props(current, bins))


def cat_props(labels: Sequence[str], categories: Sequence[str]) -> np.ndarray:
    counts = Counter(labels)
    total = max(sum(counts.get(c, 0) for c in categories), 1)
    return np.asarray([counts.get(c, 0) / total for c in categories], dtype=float)


def psi_categorical(reference: Sequence[str], current: Sequence[str]) -> float:
    cats = sorted(set(reference) | set(current))
    return _psi_from_props(cat_props(reference, cats), cat_props(current, cats))


def centroid_shift(reference: np.ndarray, current: np.ndarray) -> float:
    """1 - cosine(mean(reference), mean(current)): 0 = same direction, grows as the query distribution moves."""
    a, b = reference.mean(axis=0), current.mean(axis=0)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 1.0 - float(a @ b) / denom if denom else 0.0


def severity(psi: float, alert: float = 0.25, watch: float = 0.1) -> str:
    return "alert" if psi > alert else "watch" if psi > watch else "stable"


@dataclass
class Baseline:
    """Reference distributions captured when the model/data version was validated (or snapshotted from production)."""

    version: str
    retrieval_fuzzy: list[float] = field(default_factory=list)
    retrieval_confidence: list[float] = field(default_factory=list)
    retrieval_status: list[str] = field(default_factory=list)
    intent: list[str] = field(default_factory=list)
    embedding_centroid: list[float] | None = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> Baseline | None:
        path = path or PACKAGED_BASELINE
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


@dataclass
class SignalReport:
    signal: str
    psi: float | None
    severity: str
    n_reference: int
    n_current: int


@dataclass
class DriftReport:
    baseline_version: str
    signals: list[SignalReport]

    @property
    def alerting(self) -> list[str]:
        return [s.signal for s in self.signals if s.severity == "alert"]

    @property
    def should_retrain(self) -> bool:
        return bool(self.alerting)

    def to_dict(self) -> dict:
        return {
            "baseline_version": self.baseline_version,
            "should_retrain": self.should_retrain,
            "signals": [asdict(s) for s in self.signals],
        }


def build_report(
    baseline: Baseline,
    current: dict[str, list],
    *,
    min_events: int = 50,
    alert: float = 0.25,
) -> DriftReport:
    """`current` maps signal name -> recent values/labels. Too little data yields 'insufficient_data', never a guess."""
    specs: tuple[tuple[str, list, str, np.ndarray | None], ...] = (
        ("retrieval_fuzzy", baseline.retrieval_fuzzy, "continuous", FUZZY_BINS),
        ("retrieval_confidence", baseline.retrieval_confidence, "continuous", UNIT_BINS),
        ("retrieval_status", baseline.retrieval_status, "categorical", None),
        ("intent", baseline.intent, "categorical", None),
    )
    out: list[SignalReport] = []
    for name, ref, kind, bins in specs:
        cur = current.get(name, [])
        if len(cur) < min_events or not ref:
            out.append(SignalReport(name, None, "insufficient_data", len(ref), len(cur)))
            continue
        value = (
            psi_continuous(ref, cur, bins if bins is not None else UNIT_BINS)
            if kind == "continuous"
            else psi_categorical(ref, cur)
        )
        out.append(SignalReport(name, round(value, 4), severity(value, alert), len(ref), len(cur)))
    return DriftReport(baseline.version, out)
