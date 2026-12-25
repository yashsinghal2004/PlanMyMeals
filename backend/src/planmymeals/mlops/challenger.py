"""Challenger model: does a small neural net beat the production logistic regression on this task?

This is *model selection evidence*, not a serving path. The production scorer is a 6-feature logistic regression:
calibrated, deterministic, dependency-light, explainable. A PyTorch MLP is only worth its operational cost (a ~200 MB
dependency, non-linear behaviour that is harder to audit in a nutrition-safety product) if it clearly wins on
out-of-fold data. `compare()` evaluates it with exactly the same grouped folds and metrics, then applies an explicit
adoption rule. If it ever wins, exporting the weights to JSON for NumPy inference (no torch at runtime) is a few lines;
for a 6->8->1 network ONNX/quantisation would add complexity for no measurable benefit, so it is intentionally absent.

Needs the optional extra: pip install -e ".[ml]"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from planmymeals.mlops import metrics as M

# The MLP must beat the logistic regression by a margin larger than fold-to-fold noise, without being worse calibrated.
MIN_AUC_GAIN = 0.02
HIDDEN = 8
EPOCHS = 400
LR = 0.03
WEIGHT_DECAY = 1e-2


@dataclass(frozen=True)
class Comparison:
    logreg: dict[str, float]
    mlp: dict[str, float]
    auc_gain: float
    adopt: bool
    reason: str


def _torch() -> Any:  # imported lazily so the production package never needs torch
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('the challenger needs PyTorch: pip install -e ".[ml]"') from exc
    return torch


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, seed: int) -> np.ndarray:
    torch = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # deterministic reductions; the problem is tiny
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std < 1e-9] = 1.0
    xt = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y_train.astype(np.float32))
    net = torch.nn.Sequential(torch.nn.Linear(x_train.shape[1], HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):  # full batch: ~700 rows, so no sampler noise and fully reproducible
        opt.zero_grad()
        loss_fn(net(xt).squeeze(-1), yt).backward()
        opt.step()
    with torch.no_grad():
        logits = net(torch.tensor((x_test - mean) / std, dtype=torch.float32)).squeeze(-1)
        return torch.sigmoid(logits).numpy().astype(float)


def cross_val_predict_mlp(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold probabilities with the SAME query-grouped split as `confidence.cross_val_predict`."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    out = np.zeros(len(y))
    for k in range(folds):
        held = np.isin(groups, uniq[k::folds])
        out[held] = _fit_predict(x[~held], y[~held], x[held], seed + k)
    return out


def compare(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, logreg_oof: np.ndarray, folds: int, seed: int
) -> Comparison:
    mlp_oof = cross_val_predict_mlp(x, y, groups, folds, seed)
    lr_m, mlp_m = M.summarize(y, logreg_oof), M.summarize(y, mlp_oof)
    gain = round(mlp_m["roc_auc"] - lr_m["roc_auc"], 4)
    if gain < MIN_AUC_GAIN:
        why = f"AUC gain {gain:+.4f} < required {MIN_AUC_GAIN}; keep logistic regression"
        return Comparison(lr_m, mlp_m, gain, False, why)
    if mlp_m["ece"] > lr_m["ece"]:
        return Comparison(lr_m, mlp_m, gain, False, "better AUC but worse calibrated (ECE); keep logistic regression")
    return Comparison(lr_m, mlp_m, gain, True, f"AUC gain {gain:+.4f} with no calibration loss; worth a serving path")
