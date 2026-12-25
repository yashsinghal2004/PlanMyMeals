"""Data contract for the food catalogue (`foods.csv`): the interface between whoever curates nutrition data and
the services that trust it for health-adjacent output.

Violations are split into *errors* (the file must not ship: CI fails) and *warnings* (curator should look).
    python -m planmymeals.data.contract [path]
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from planmymeals.core.config import PACKAGE_DIR
from planmymeals.domain.models import Allergen, Diet, MealType

COLUMNS = [
    *("id", "name", "aliases", "category", "cuisine", "serving", "serving_g"),
    *("calories", "protein_g", "carbs_g", "fat_g", "diet", "allergens", "meal_types"),
]
PROVENANCE_COLUMNS = ["source", "license", "serving_basis", "verification", "allergen_status"]
ID_RE = re.compile(r"^f\d{3,}$")
# Hard physical bounds per serving (not typical values): anything outside is a data-entry error.
BOUNDS = {"serving_g": (1, 1500), "calories": (0, 2500), "protein_g": (0, 150), "carbs_g": (0, 300), "fat_g": (0, 200)}
ATWATER_TOLERANCE = 0.30  # |4P + 4C + 9F - kcal| / kcal; fibre/alcohol/rounding explain small gaps, not large ones
ANIMAL_ALLERGENS = {"dairy", "egg", "fish", "shellfish"}


@dataclass
class ContractReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _split(v: str) -> list[str]:
    return [p.strip() for p in v.split(";") if p.strip()]


def validate(path: Path) -> ContractReport:
    rep = ContractReport()
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        if header not in (COLUMNS, COLUMNS + PROVENANCE_COLUMNS):
            rep.errors.append(f"columns must be exactly {COLUMNS}, got {reader.fieldnames}")
            return rep
        ids: set[str] = set()
        names: defaultdict[str, list[str]] = defaultdict(list)
        valid_allergens = {a.value for a in Allergen}
        for line, row in enumerate(reader, start=2):
            rep.rows += 1
            where = f"line {line} ({row['id']})"
            if not ID_RE.match(row["id"]):
                rep.errors.append(f"{where}: id must look like f001")
            if row["id"] in ids:
                rep.errors.append(f"{where}: duplicate id")
            ids.add(row["id"])
            try:
                num = {k: float(row[k]) for k in BOUNDS}
            except ValueError:
                rep.errors.append(f"{where}: non-numeric nutrition value")
                continue
            for k, (lo, hi) in BOUNDS.items():
                if not lo <= num[k] <= hi:
                    rep.errors.append(f"{where}: {k}={num[k]} outside [{lo}, {hi}]")
            if num["calories"] > 0:
                atwater = 4 * num["protein_g"] + 4 * num["carbs_g"] + 9 * num["fat_g"]
                gap = abs(atwater - num["calories"]) / num["calories"]
                if gap > ATWATER_TOLERANCE and abs(atwater - num["calories"]) > 25:
                    rep.warnings.append(f"{where}: macros imply {atwater:.0f} kcal but calories={num['calories']:.0f}")
            if row["diet"] not in {d.value for d in Diet}:
                rep.errors.append(f"{where}: unknown diet '{row['diet']}'")
            allergens = set(_split(row["allergens"]))
            if allergens - valid_allergens:
                rep.errors.append(f"{where}: unknown allergen(s) {sorted(allergens - valid_allergens)}")
            if row["diet"] == "vegan" and allergens & ANIMAL_ALLERGENS:
                bad = sorted(allergens & ANIMAL_ALLERGENS)
                rep.errors.append(f"{where}: vegan food lists animal allergen(s) {bad}")
            if row["diet"] == "vegetarian" and allergens & {"fish", "shellfish"}:
                rep.errors.append(f"{where}: vegetarian food lists fish/shellfish")
            if len(header) > len(COLUMNS):
                if not (row["source"].strip() and row["license"].strip()):
                    rep.errors.append(f"{where}: source and license are required")
                if row["verification"] not in ("sample", "verified"):
                    rep.errors.append(f"{where}: verification must be sample or verified")
                if row["allergen_status"] not in ("declared", "unknown"):
                    rep.errors.append(f"{where}: allergen_status must be declared or unknown")
            if not set(_split(row["meal_types"])) <= {m.value for m in MealType} or not _split(row["meal_types"]):
                rep.errors.append(f"{where}: invalid meal_types '{row['meal_types']}'")
            for n in [row["name"], *_split(row["aliases"])]:
                names[re.sub(r"\W+", " ", n.lower()).strip()].append(row["id"])
        for n, owners in names.items():
            if len(set(owners)) > 1:
                rep.errors.append(f"name/alias '{n}' is claimed by several foods: {sorted(set(owners))}")
    return rep


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PACKAGE_DIR / "data" / "foods.csv"
    rep = validate(path)
    for w in rep.warnings:
        print("WARN ", w)
    for e in rep.errors:
        print("ERROR", e)
    print(f"{rep.rows} rows, {len(rep.errors)} errors, {len(rep.warnings)} warnings")
    raise SystemExit(0 if rep.ok else 1)


if __name__ == "__main__":
    main()
