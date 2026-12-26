"""The retrain job's promotion rules, on copies of the shipped model and baseline: the real tree is never written."""

from __future__ import annotations

import json
import shutil

import pytest

from planmymeals.mlops import retrain


@pytest.fixture
def package(tmp_path, monkeypatch):
    model, baseline = tmp_path / "confidence_model.json", tmp_path / "drift_baseline.json"
    shutil.copy(retrain.PACKAGED_MODEL, model)
    shutil.copy(retrain.PACKAGED_BASELINE, baseline)
    monkeypatch.setattr(retrain, "PACKAGED_MODEL", model)
    monkeypatch.setattr(retrain, "PACKAGED_BASELINE", baseline)
    return model, baseline


def snapshot(files):
    return [f.read_bytes() for f in files]


async def test_unchanged_data_publishes_nothing(package, tmp_path, capsys):
    before = snapshot(package)
    assert await retrain.run(tmp_path / "registry", True, 0.9, 0.1) == 0
    assert snapshot(package) == before
    assert "no change" in capsys.readouterr().out


async def test_a_model_below_the_floor_leaves_the_shipped_one_alone(package, tmp_path):
    before = snapshot(package)
    assert await retrain.run(tmp_path / "registry", True, 1.01, 0.1) == 1
    assert snapshot(package) == before
    assert not (tmp_path / "registry" / retrain.MODEL_NAME / "latest.json").exists()


async def test_an_empty_registry_still_compares_with_the_shipped_model(package, tmp_path, monkeypatch, capsys):
    """CI starts with no registry, so without this the no-regression rule never ran there."""
    model, _ = package
    shipped = json.loads(model.read_text(encoding="utf-8"))
    model.write_text(json.dumps({**shipped, "version": "older"}), encoding="utf-8")
    real_fit = retrain.fit

    def worse(x, y, **kwargs):  # type: ignore[no-untyped-def]
        fitted = real_fit(x, y, **kwargs)
        return type(fitted)(weights=-fitted.weights, bias=fitted.bias, mean=fitted.mean, std=fitted.std)

    monkeypatch.setattr(retrain, "fit", worse)
    before = snapshot(package)
    assert await retrain.run(tmp_path / "registry", True, 0.9, 0.1) == 1
    assert snapshot(package) == before
    assert "regresses against the shipped model" in capsys.readouterr().err
