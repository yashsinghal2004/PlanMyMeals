import json

import numpy as np
import pytest

from planmymeals.mlops import metrics as M
from planmymeals.mlops.confidence import FEATURES, ConfidenceModel, cross_val_predict, fit
from planmymeals.mlops.registry import ModelRegistry
from planmymeals.monitoring.drift import (
    FUZZY_BINS,
    Baseline,
    build_report,
    centroid_shift,
    psi_categorical,
    psi_continuous,
    severity,
)

RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ metrics
def test_roc_auc_known_values():
    assert M.roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert M.roc_auc(np.array([0, 1]), np.array([0.2, 0.9])) == 1.0
    assert M.roc_auc(np.array([1, 0]), np.array([0.2, 0.9])) == 0.0
    assert M.roc_auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5  # ties
    assert np.isnan(M.roc_auc(np.array([1, 1]), np.array([0.3, 0.4])))


def test_average_precision_matches_hand_computation():
    # ranking by score: [1, 0, 1] -> precision at hits = 1/1 and 2/3 -> AP = (1 + 2/3) / 2
    assert M.average_precision(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7])) == pytest.approx(5 / 6)


def test_ece_zero_for_perfectly_calibrated_and_large_for_overconfident():
    y = np.array([1] * 8 + [0] * 2)
    assert M.expected_calibration_error(y, np.full(10, 0.8)) == pytest.approx(0.0)
    assert M.expected_calibration_error(y, np.full(10, 0.99)) > 0.15


# ------------------------------------------------------------------ drift
def test_psi_is_zero_for_identical_and_large_for_shifted_distributions():
    ref = RNG.normal(80, 8, 2000).clip(0, 100)
    same = RNG.normal(80, 8, 2000).clip(0, 100)
    shifted = RNG.normal(55, 12, 2000).clip(0, 100)
    assert psi_continuous(ref, same, FUZZY_BINS) < 0.05
    assert psi_continuous(ref, shifted, FUZZY_BINS) > 0.25


def test_psi_categorical_detects_label_shift():
    ref = ["log_meal"] * 60 + ["meal_plan"] * 30 + ["help"] * 10
    assert psi_categorical(ref, ref) == pytest.approx(0.0)
    shifted = ["log_meal"] * 10 + ["meal_plan"] * 10 + ["out_of_scope"] * 80  # new category appears
    assert psi_categorical(ref, shifted) > 0.25


def test_centroid_shift_detects_embedding_drift():
    base = RNG.normal(0, 1, (200, 16)) + np.array([5.0] + [0.0] * 15)
    same = RNG.normal(0, 1, (200, 16)) + np.array([5.0] + [0.0] * 15)
    moved = RNG.normal(0, 1, (200, 16)) + np.array([0.0, 5.0] + [0.0] * 14)
    assert centroid_shift(base, same) < 0.01
    assert centroid_shift(base, moved) > 0.5


def test_severity_bands():
    assert (severity(0.05), severity(0.15), severity(0.4)) == ("stable", "watch", "alert")


def test_report_refuses_to_guess_with_too_little_data_and_flags_real_shift():
    base = Baseline("v1", retrieval_fuzzy=list(RNG.normal(85, 6, 300).clip(0, 100)), intent=["log_meal"] * 100)
    r = build_report(base, {"retrieval_fuzzy": [10.0] * 5, "intent": []}, min_events=50)
    assert {s.severity for s in r.signals} == {"insufficient_data"} and not r.should_retrain
    r = build_report(base, {"retrieval_fuzzy": [20.0] * 200, "intent": ["help"] * 200}, min_events=50)
    assert "retrieval_fuzzy" in r.alerting and "intent" in r.alerting and r.should_retrain


def test_baseline_roundtrip(tmp_path):
    b = Baseline("v9", retrieval_fuzzy=[1.0, 2.0], intent=["help"])
    b.save(tmp_path / "b.json")
    assert Baseline.load(tmp_path / "b.json") == b
    assert Baseline.load(tmp_path / "missing.json") is None


# ------------------------------------------------------------------ confidence model
def _toy(n=400):
    x = RNG.normal(size=(n, len(FEATURES)))
    y = (x[:, 0] + 0.5 * x[:, 1] + RNG.normal(0, 0.5, n)) > 0
    return x, y


def test_logistic_fit_is_deterministic_and_discriminative():
    x, y = _toy()
    m1, m2 = fit(x, y), fit(x, y)
    assert np.allclose(m1.weights, m2.weights)
    assert M.roc_auc(y, m1.predict(x)) > 0.9
    assert m1.weights[0] > m1.weights[3]  # recovers which feature actually matters


def test_cross_val_is_group_disjoint_and_honest():
    x, y = _toy(300)
    groups = np.repeat(np.arange(60), 5)
    oof = cross_val_predict(x, y, groups, folds=5, seed=1)
    assert 0.8 < M.roc_auc(y, oof) <= 1.0


def test_model_json_roundtrip_and_feature_guard():
    x, y = _toy()
    m = fit(x, y)
    again = ConfidenceModel.from_json(json.loads(json.dumps(m.to_json())))
    assert np.allclose(m.predict(x), again.predict(x))
    bad = m.to_json() | {"features": ["other"]}
    with pytest.raises(ValueError, match="different feature set"):
        ConfidenceModel.from_json(bad)


def test_packaged_confidence_model_is_loadable_and_calibrated_direction():
    m = ConfidenceModel.load()
    assert m is not None
    strong = np.array([[1.0, 1.0, 1.0, 1.0, 0.0, 0.9]])
    weak = np.array([[0.62, 0.3, 0.4, 0.3, 0.8, 0.0]])
    assert m.predict(strong)[0] > 0.9 > 0.5 > m.predict(weak)[0]


# ------------------------------------------------------------------ registry
def test_registry_versions_are_content_addressed_and_promotion_is_explicit(tmp_path):
    reg = ModelRegistry(tmp_path)
    kw = dict(data_hash="abc", params={"l2": 1.0}, metrics={"oof_roc_auc": 0.99}, seed=7)
    a = reg.register("m", {"w": [1]}, **kw)
    b = reg.register("m", {"w": [1]}, **kw)
    c = reg.register("m", {"w": [2]}, **(kw | {"data_hash": "other"}))
    assert a.version == b.version != c.version  # same inputs -> same version
    assert reg.latest("m") is None  # registering never auto-promotes
    reg.promote(a)
    assert reg.latest("m").version == a.version
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 3  # every run is in the ledger
    assert a.meta["data_sha256"] == "abc" and a.meta["seed"] == 7
