"""'What can I eat?': rank catalogue foods that fit what is left of today's budget. Pure and deterministic."""

from __future__ import annotations

from collections.abc import Collection, Iterable

from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import Allergen, Diet, FoodItem, Macros, MealType

DEFAULT_SNACK_CAP_KCAL = 350  # when no calorie budget is known, keep suggestions snack-sized


def suggest_foods(
    catalog: FoodCatalog,
    diet: Diet,
    allergies: Iterable[Allergen],
    *,
    remaining: Macros | None = None,
    meal_type: MealType | None = None,
    high_protein: bool = False,
    low_carb: bool = False,
    exclude: Collection[str] = (),
    k: int = 5,
) -> list[FoodItem]:
    """Safe foods (diet + allergies) that fit the remaining calories, one per category for variety."""
    budget = remaining.calories if remaining is not None else DEFAULT_SNACK_CAP_KCAL
    if budget <= 0:
        return []
    banned = set(exclude)
    pool = [
        f
        for f in catalog.allowed_for(diet, allergies, meal_type)
        if 0 < f.macros.calories <= budget and f.id not in banned
    ]

    def density(f: FoodItem) -> float:
        return f.macros.protein_g / f.macros.calories

    def fit(f: FoodItem) -> float:  # prefer a serving that uses a meaningful share of the budget, without exceeding it
        return abs(0.6 * budget - f.macros.calories) / budget

    def carb_share(f: FoodItem) -> float:  # fraction of the food's calories that come from carbohydrate
        return 4 * f.macros.carbs_g / f.macros.calories

    if low_carb:
        key = lambda f: (carb_share(f), -density(f), f.id)  # noqa: E731
    elif high_protein:
        key = lambda f: (-density(f), fit(f), f.id)  # noqa: E731
    else:
        key = lambda f: (fit(f), -density(f), f.id)  # noqa: E731
    chosen: list[FoodItem] = []
    seen: set[str] = set()
    for f in sorted(pool, key=key):
        if f.category in seen:
            continue
        seen.add(f.category)
        chosen.append(f)
        if len(chosen) == k:
            break
    return chosen
