"""Loads and validates the food catalogue CSV."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from pathlib import Path

from planmymeals.domain.models import Allergen, Diet, FoodItem, Macros, MealType


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


def _provenance(row: dict) -> dict:
    """Optional columns; a file without them is the sample catalogue (the defaults on FoodItem)."""
    out: dict = {}
    if row.get("source"):
        out["source"] = row["source"]
    if row.get("verification"):
        out["verified"] = row["verification"] == "verified"
    if row.get("allergen_status"):
        out["allergens_known"] = row["allergen_status"] == "declared"
    return out


class FoodCatalog:
    def __init__(self, foods: Iterable[FoodItem]) -> None:
        self._foods = list(foods)
        self._by_id = {f.id: f for f in self._foods}
        if len(self._by_id) != len(self._foods):
            raise ValueError("duplicate food ids in catalogue")

    @classmethod
    def from_csv(cls, path: Path) -> FoodCatalog:
        foods: list[FoodItem] = []
        with open(path, newline="", encoding="utf-8") as fh:
            for line_no, row in enumerate(csv.DictReader(fh), start=2):
                try:
                    foods.append(
                        FoodItem(
                            id=row["id"],
                            name=row["name"],
                            aliases=tuple(_split(row["aliases"])),
                            category=row["category"],
                            cuisine=row["cuisine"],
                            serving=row["serving"],
                            serving_g=float(row["serving_g"]),
                            macros=Macros(
                                calories=float(row["calories"]),
                                protein_g=float(row["protein_g"]),
                                carbs_g=float(row["carbs_g"]),
                                fat_g=float(row["fat_g"]),
                            ),
                            diet=Diet(row["diet"]),
                            allergens=frozenset(Allergen(a) for a in _split(row["allergens"])),
                            meal_types=frozenset(MealType(m) for m in _split(row["meal_types"])),
                            **_provenance(row),
                        )
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path.name}:{line_no}: invalid row: {exc}") from exc
        return cls(foods)

    def __len__(self) -> int:
        return len(self._foods)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._foods)

    def get(self, food_id: str) -> FoodItem | None:
        return self._by_id.get(food_id)

    def all(self) -> list[FoodItem]:
        return list(self._foods)

    def matching(self, term: str) -> list[FoodItem]:
        """Foods whose name or alias contains `term` as a whole word (for "I don't like paneer")."""
        words = re.findall(r"[a-z]+", term.lower())
        if not words:
            return []
        needle = re.compile(r"\b" + r"\W+".join(re.escape(w) for w in words) + r"s?\b")
        return [f for f in self._foods if any(needle.search(n.lower()) for n in f.names)]

    def without(self, food_ids: Iterable[str]) -> FoodCatalog:
        """A view of the catalogue minus some foods (the user's dislikes)."""
        drop = set(food_ids)
        return FoodCatalog(f for f in self._foods if f.id not in drop)

    def allowed_for(
        self, diet: Diet, allergies: Iterable[Allergen], meal_type: MealType | None = None
    ) -> list[FoodItem]:
        banned = set(allergies)
        return [
            f for f in self._foods if f.is_allowed(diet, banned) and (meal_type is None or meal_type in f.meal_types)
        ]
