"""Reproducible training job for the retrieval-confidence model + drift baseline.

    python -m planmymeals.mlops.retrain [--registry models] [--publish] [--min-auc 0.9]

Deterministic: fixed seed, content-hashed inputs, NumPy Newton solver. The same data + params always produce the same
version id, so a scheduled run on unchanged data is a no-op. A candidate is promoted only if it clears absolute
quality gates AND does not regress against the currently promoted model (champion/challenger).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

from planmymeals.core.config import PACKAGE_DIR
from planmymeals.data.catalog import FoodCatalog
from planmymeals.mlops import metrics as M
from planmymeals.mlops.confidence import (
    FEATURES,
    PACKAGED_MODEL,
    ConfidenceModel,
    cross_val_predict,
    feature_matrix,
    fit,
)
from planmymeals.mlops.registry import ModelRegistry, ModelVersion, sha256_files
from planmymeals.monitoring.drift import PACKAGED_BASELINE, Baseline
from planmymeals.retrieval.hybrid import HybridRetriever, resolve

BACKEND = Path(__file__).resolve().parents[3]
DATASETS = BACKEND / "evals" / "datasets"
FOODS = PACKAGE_DIR / "data" / "foods.csv"
SEED = 7
PARAMS: dict = {"l2": 1.0, "folds": 5, "top_k": 6, "features": list(FEATURES)}
MODEL_NAME = "retrieval-confidence"


def _load_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATASETS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


async def build_dataset(catalog: FoodCatalog) -> tuple[np.ndarray, np.ndarray, np.ndarray, Baseline]:
    retriever = HybridRetriever(catalog)  # no confidence model: features must not depend on a previous version
    by_name = {f.name: f.id for f in catalog}
    xs, ys, gs = [], [], []
    fuzzy_top, status = [], []
    for qid, row in enumerate(r for r in _load_jsonl("retrieval.jsonl") if "expect" in r):
        hits = await retriever.search(row["query"], k=PARAMS["top_k"])
        if not hits:
            continue
        xs.append(feature_matrix(hits))
        ys.append([h.food.id == by_name[row["expect"]] for h in hits])
        gs.append([qid] * len(hits))
        fuzzy_top.append(hits[0].fuzzy)
        status.append(resolve(hits).status)
    x, y, g = np.vstack(xs), np.concatenate(ys), np.concatenate(gs)
    base = Baseline(
        version="bootstrap-eval-set",
        retrieval_fuzzy=[round(v, 2) for v in fuzzy_top],
        retrieval_status=status,
        intent=[r["intent"] for r in _load_jsonl("extraction.jsonl")],
    )
    return x, y, g, base


def evaluate(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[dict, ConfidenceModel]:
    metrics, model, _ = evaluate_with_oof(x, y, g)
    return metrics, model


def evaluate_with_oof(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[dict, ConfidenceModel, np.ndarray]:
    oof = cross_val_predict(x, y, g, folds=PARAMS["folds"], seed=SEED)
    model = fit(x, y, l2=PARAMS["l2"])
    heuristic = x[:, FEATURES.index("fuzzy")]  # the single-feature baseline we must beat
    metrics = {f"oof_{k}": v for k, v in M.summarize(y, oof).items()}
    metrics["baseline_fuzzy_roc_auc"] = round(M.roc_auc(y, heuristic), 4)
    p, r = M.precision_recall_at(y, oof, 0.5)
    metrics["oof_precision@0.5"], metrics["oof_recall@0.5"] = round(p, 4), round(r, 4)
    return metrics, model, oof


def challenger_report(x: np.ndarray, y: np.ndarray, g: np.ndarray, oof: np.ndarray) -> dict:
    """Optional (needs `.[ml]`): PyTorch MLP vs the production logistic regression, plus a reliability table.
    Informational: it never changes what is promoted. Adoption of a new model type is a deliberate, reviewed change."""
    from planmymeals.mlops import challenger
    from planmymeals.mlops.report import reliability_table

    c = challenger.compare(x, y, g, oof, PARAMS["folds"], SEED)
    print("\nreliability (production model, out-of-fold):\n" + reliability_table(y, oof).to_string())
    return {
        "logreg_roc_auc": c.logreg["roc_auc"],
        "mlp_roc_auc": c.mlp["roc_auc"],
        "logreg_ece": c.logreg["ece"],
        "mlp_ece": c.mlp["ece"],
        "auc_gain": c.auc_gain,
        "adopt_mlp": c.adopt,
        "reason": c.reason,
    }


def gate(metrics: dict, champion: ModelVersion | None, min_auc: float, max_ece: float) -> list[str]:
    problems = []
    if metrics["oof_roc_auc"] < min_auc:
        problems.append(f"ROC-AUC {metrics['oof_roc_auc']} < {min_auc}")
    if metrics["oof_ece"] > max_ece:
        problems.append(f"ECE {metrics['oof_ece']} > {max_ece}")
    if champion and metrics["oof_roc_auc"] < champion.meta["metrics"].get("oof_roc_auc", 0) - 0.01:
        problems.append("regresses against the promoted model")
    return problems


def _data_hash() -> str:
    return sha256_files(FOODS, DATASETS / "retrieval.jsonl", DATASETS / "extraction.jsonl")


def shipped_model() -> tuple[str | None, ConfidenceModel | None]:
    """The promoted model that is in the package: (version, model)."""
    if not PACKAGED_MODEL.exists():
        return None, None
    data = json.loads(PACKAGED_MODEL.read_text(encoding="utf-8"))
    return data.get("version"), ConfidenceModel.from_json(data)


def check_fresh() -> int:
    """CI guard: the model shipped in the package must have been trained on the data + params in the repo."""
    expected = ModelRegistry.version_for(_data_hash(), PARAMS, SEED)
    shipped = json.loads(PACKAGED_MODEL.read_text(encoding="utf-8")).get("version") if PACKAGED_MODEL.exists() else None
    if shipped != expected:
        print(f"STALE: packaged model is {shipped}, data/params imply {expected}. Run: make retrain", file=sys.stderr)
        return 1
    print(f"packaged model {shipped} matches the data in this commit")
    return 0


async def run(registry_dir: Path, publish: bool, min_auc: float, max_ece: float, with_challenger: bool = False) -> int:
    catalog = FoodCatalog.from_csv(FOODS)
    x, y, g, baseline = await build_dataset(catalog)
    metrics, model, oof = evaluate_with_oof(x, y, g)
    if with_challenger:
        verdict = challenger_report(x, y, g, oof)
        print(json.dumps({"challenger": verdict}, indent=2))
    data_hash = _data_hash()
    registry = ModelRegistry(registry_dir)
    champion = registry.latest(MODEL_NAME)
    mv = registry.register(MODEL_NAME, model.to_json(), data_hash=data_hash, params=PARAMS, metrics=metrics, seed=SEED)
    problems = gate(metrics, champion if champion and champion.version != mv.version else None, min_auc, max_ece)
    shipped_version, shipped = shipped_model()
    # A fresh checkout (CI) has an empty registry, so the shipped model is the champion. Both score the same rows.
    if champion is None and shipped is not None and shipped_version != mv.version:
        floor = M.roc_auc(y, shipped.predict(x)) - 0.01
        problems += ["regresses against the shipped model"] if M.roc_auc(y, model.predict(x)) < floor else []
    print(json.dumps({"version": mv.version, "metrics": metrics, "gate_failures": problems}, indent=2))
    if problems:
        print("NOT promoted:", "; ".join(problems), file=sys.stderr)
        return 1
    registry.promote(mv)
    if publish and shipped_version == mv.version:  # keep the reviewed model and its drift baseline byte for byte
        print(f"no change: {mv.version} is already the shipped model")
    elif publish:  # ship the promoted artefact + matching drift baseline inside the package
        baseline.retrieval_confidence = [round(float(p), 4) for p in model.predict(x[_first_rows(g)])]
        PACKAGED_MODEL.write_text(json.dumps({**model.to_json(), "version": mv.version}, indent=1), encoding="utf-8")
        baseline.version = f"{mv.version}"
        baseline.save(PACKAGED_BASELINE)
        print(f"published {PACKAGED_MODEL.name} and {PACKAGED_BASELINE.name} (version {mv.version})")
    return 0


def _first_rows(groups: np.ndarray) -> np.ndarray:
    """Index of each query's top-ranked candidate (rows are stored in rank order within a group)."""
    return np.unique(groups, return_index=True)[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=BACKEND / "models")
    ap.add_argument("--publish", action="store_true", help="write the promoted model + baseline into the package")
    ap.add_argument("--min-auc", type=float, default=0.90)
    ap.add_argument("--max-ece", type=float, default=0.10)
    ap.add_argument("--challenger", action="store_true", help="also compare a PyTorch MLP (needs the [ml] extra)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the packaged model is stale vs the data")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check_fresh())
    raise SystemExit(asyncio.run(run(a.registry, a.publish, a.min_auc, a.max_ece, a.challenger)))


if __name__ == "__main__":
    main()
