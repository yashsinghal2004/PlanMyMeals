"""Import an authorised, licensed nutrition table into a *new* catalogue file.

    python -m planmymeals.data.importer source.csv --out merged.csv

Input columns: name, aliases, category, cuisine, serving, serving_g, basis (per_serving | per_100g), calories,
protein_g, carbs_g, fat_g, diet, allergens, meal_types, source, license, verification (sample | verified).
`allergens`: a ;-list, the word `none` when the source states there are none, or blank = unknown (never "none").
Nothing is guessed, the bundled foods.csv is never modified, and any error writes no output. Point the app at the
result with PMM_FOOD_DATA_PATH."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

from planmymeals.core.config import PACKAGE_DIR
from planmymeals.data.contract import COLUMNS, PROVENANCE_COLUMNS, validate

NUTRIENTS = ("calories", "protein_g", "carbs_g", "fat_g")
REQUIRED = ("name", "category", "cuisine", "serving", "serving_g", "basis", *NUTRIENTS, "diet", "meal_types",
            "source", "license", "verification")  # fmt: skip


def _key(name: str) -> str:
    return re.sub(r"\W+", " ", name.lower()).strip()


def _number(value: str, field: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{field}={value!r} is not a number (units belong in the column name)") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field}={value!r} must be a finite, non-negative number")
    return number


def merge(source: Path, base: Path, out: Path) -> list[str]:
    """Returns the errors; `out` is written only when there are none."""
    if out.resolve() in (base.resolve(), source.resolve()):
        return ["--out must be a new file"]
    with open(base, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row.setdefault("source", "bundled sample values (uncited)")
        row.setdefault("license", "MIT (project sample data)")
        row.setdefault("serving_basis", "per_serving")
        row.setdefault("verification", "sample")
        row.setdefault("allergen_status", "declared")
    taken = {_key(n): r["id"] for r in rows for n in [r["name"], *r["aliases"].split(";")] if n.strip()}
    next_id = max([999, *[int(r["id"][1:]) for r in rows]]) + 1
    errors: list[str] = []
    with open(source, newline="", encoding="utf-8-sig") as fh:
        for line, raw in enumerate(csv.DictReader(fh), start=2):
            item = {k: (v or "").strip() for k, v in raw.items() if k}
            if missing := [k for k in REQUIRED if not item.get(k)]:
                errors.append(f"line {line}: missing {missing}")
                continue
            try:
                grams = _number(item["serving_g"], "serving_g")
                if item["basis"] not in ("per_serving", "per_100g"):
                    raise ValueError("basis must be per_serving or per_100g")
                factor = grams / 100 if item["basis"] == "per_100g" else 1.0
                values = {k: round(_number(item[k], k) * factor, 1) for k in NUTRIENTS}
            except ValueError as exc:
                errors.append(f"line {line}: {exc}")
                continue
            names = [n for n in [item["name"], *item.get("aliases", "").split(";")] if n.strip()]
            if clash := [n for n in names if _key(n) in taken]:
                errors.append(f"line {line}: duplicate name/alias {clash} (already {taken[_key(clash[0])]})")
                continue
            food_id = f"f{next_id}"
            next_id += 1
            taken.update({_key(n): food_id for n in names})
            allergens = item.get("allergens", "")
            rows.append(
                {
                    **{k: item.get(k, "") for k in ("name", "aliases", "category", "cuisine", "serving", "diet")},
                    "id": food_id,
                    "serving_g": f"{grams:g}",
                    **{k: f"{v:g}" for k, v in values.items()},
                    "allergens": "" if allergens.lower() == "none" else allergens,
                    "meal_types": item["meal_types"],
                    "source": item["source"],
                    "license": item["license"],
                    "serving_basis": item["basis"],
                    "verification": item["verification"],
                    "allergen_status": "declared" if allergens else "unknown",
                }
            )
    if errors:
        return errors
    temp = out.with_suffix(out.suffix + ".tmp")
    with open(temp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS + PROVENANCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = validate(temp)
    if not report.ok:
        temp.unlink()
        return report.errors
    temp.replace(out)
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge a licensed food table into a new catalogue file")
    ap.add_argument("source", type=Path)
    ap.add_argument("--base", type=Path, default=PACKAGE_DIR / "data" / "foods.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    errors = merge(args.source, args.base, args.out)
    print("\n".join(errors) if errors else f"wrote {args.out}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
