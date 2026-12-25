"""Provenance, unknown allergens and the importer."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from evals import catalog_audit

from planmymeals.agents.presenters import food_info_text
from planmymeals.core.config import PACKAGE_DIR
from planmymeals.data.catalog import FoodCatalog
from planmymeals.data.importer import merge
from planmymeals.domain.models import Allergen, Diet

BASE = PACKAGE_DIR / "data" / "foods.csv"
ROW = {
    "name": "Ragi Mudde", "aliases": "ragi ball", "category": "grain", "cuisine": "indian", "serving": "1 ball",
    "serving_g": "200", "basis": "per_100g", "calories": "110", "protein_g": "2.5", "carbs_g": "23", "fat_g": "0.6",
    "diet": "vegan", "allergens": "", "meal_types": "lunch;dinner", "source": "TEST FIXTURE, not real data",
    "license": "test-only", "verification": "sample",
}  # fmt: skip


def write(tmp_path, *rows):
    path = tmp_path / "in.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ROW))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_bundled_catalogue_matches_its_manifest_and_is_marked_sample(catalog):
    manifest = json.loads((PACKAGE_DIR / "data" / "catalog_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(BASE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == manifest["sha256_lf"]
    assert len(catalog) == manifest["rows"] and not any(f.verified for f in catalog)
    assert "not verified" in food_info_text(catalog.all()[0], [])


def test_import_converts_basis_keeps_provenance_and_treats_blank_allergens_as_unknown(tmp_path):
    out = tmp_path / "merged.csv"
    assert merge(write(tmp_path, ROW), BASE, out) == []
    food = next(f for f in FoodCatalog.from_csv(out) if f.name == "Ragi Mudde")
    assert food.macros.calories == 220 and food.source == ROW["source"] and not food.allergens_known
    assert food.is_allowed(Diet.VEGAN, set()) and not food.is_allowed(Diet.VEGAN, {Allergen.NUTS})
    assert "Allergens: unknown" in food_info_text(food, [])


def test_declared_none_is_different_from_blank(tmp_path):
    out = tmp_path / "merged.csv"
    assert merge(write(tmp_path, {**ROW, "allergens": "none"}), BASE, out) == []
    assert next(f for f in FoodCatalog.from_csv(out) if f.name == "Ragi Mudde").allergens_known


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"calories": "110 kcal"}, "not a number"),
        ({"serving_g": "-5"}, "non-negative"),
        ({"basis": "per cup"}, "basis"),
        ({"source": ""}, "missing"),
        ({"license": ""}, "missing"),
        ({"name": "Chapati"}, "duplicate"),
        ({"calories": "99999"}, "outside"),
    ],
)
def test_import_rejects_and_writes_nothing(tmp_path, change, message):
    out = tmp_path / "merged.csv"
    errors = merge(write(tmp_path, {**ROW, **change}), BASE, out)
    assert errors and message in errors[0] and not out.exists()


def test_import_never_overwrites_the_base(tmp_path):
    assert merge(write(tmp_path, ROW), BASE, BASE) == ["--out must be a new file"]


def test_committed_catalogue_audit_matches_the_data():
    assert catalog_audit.main(["--check"]) == 0, "run: python -m evals.catalog_audit"
