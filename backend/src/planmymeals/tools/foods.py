"""Food facts, comparisons and suggestions, all from the catalogue."""

from __future__ import annotations

from langchain_core.tools import tool

from planmymeals.agents import presenters as view
from planmymeals.core.scope import current
from planmymeals.domain.models import FoodItem, Macros, MealType
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.recommend import suggest_foods as pick_foods
from planmymeals.retrieval.hybrid import resolve
from planmymeals.tools._common import not_found, refuse, reply

_MISSING = (
    "I couldn't find \"{q}\" in my food catalogue, so I won't guess its nutrition. Try a simpler or more common name."
)


@tool
async def food_info(query: str) -> str:
    """Nutrition (calories, protein, carbs, fat per serving), diet label and allergens of ONE food, plus whether it fits
    the user's diet and allergies. Only calories and macros are tracked (no sugar, fibre, sodium, vitamins)."""
    user, d = current()
    found = resolve(await d.retriever.search(query, k=4))
    if not_found(found):
        return refuse(_MISSING.format(q=query))
    if found.status == "ambiguous":
        return reply(view.food_options_text(query, [h.food for h in found.hits[:4]]), ambiguous=True)
    food = found.best.food  # type: ignore[union-attr]  # not_found() ruled out None
    profile = await d.profiles.get(user)
    flags = []
    if clash := sorted(a.value for a in food.allergens & set(profile.allergies)):
        flags.append(f"it contains {', '.join(clash)}, which is on your allergy list.")
    if profile.allergies and not food.allergens_known:
        flags.append("its allergens are unknown, so I can't say it is safe for your allergies.")
    elif not food.is_allowed(profile.diet, set(profile.allergies)) and not clash:
        flags.append(f"it isn't {profile.diet.value}.")
    text = view.food_info_text(food, flags)
    if profile.is_complete:
        share = food.macros.calories / compute_targets(profile).calories * 100
        text += f"\nOne serving is about {share:.0f}% of your daily calorie target."
    return reply(
        text,
        food={
            "id": food.id,
            "name": food.name,
            "diet": str(food.diet),
            "allergens": sorted(a.value for a in food.allergens),
            "allergen_status": "declared" if food.allergens_known else "unknown",
            "verified": food.verified,
        },
        fits_user=food.is_allowed(profile.diet, set(profile.allergies)),
    )


@tool
async def compare_foods(food_a: str, food_b: str) -> str:
    """Side-by-side nutrition of two foods (per serving)."""
    _, d = current()
    foods: list[FoodItem] = []
    for q in (food_a, food_b):
        found = resolve(await d.retriever.search(q, k=4))
        if not_found(found):
            return refuse(f"I couldn't find \"{q}\" in my food catalogue, so I can't compare it.")
        if found.status == "ambiguous":
            return reply(view.food_options_text(q, [h.food for h in found.hits[:4]]), ambiguous=True)
        foods.append(found.best.food)  # type: ignore[union-attr]
    if foods[0].id == foods[1].id:
        return refuse(f"Those both match {foods[0].name}. Try two different foods.")
    text = view.compare_text(foods[0], foods[1])
    for q, f in zip((food_a, food_b), foods, strict=True):
        if q.lower() not in {n.lower() for n in f.names}:
            text += f'\nNote: I matched "{q}" to "{f.name}", so this may not be a like-for-like comparison.'
    return reply(text)


@tool
async def suggest_foods(
    budget_kcal: float | None = None,
    meal_type: MealType | None = None,
    high_protein: bool = False,
    low_carb: bool = False,
) -> str:
    """Suggest catalogue foods that fit the user's diet, allergies, dislikes and remaining calories today.
    `budget_kcal` only if the user states how many calories they have."""
    user, d = current()
    profile = await d.profiles.get(user)
    day = await d.tracking.day_summary(user, d.tracking.clock().date(), await d.profiles.targets(user))
    remaining = day.remaining
    if budget_kcal:  # never exceed what's actually left
        remaining = Macros(calories=min(budget_kcal, remaining.calories) if remaining is not None else budget_kcal)
    if remaining is not None and remaining.calories <= 0:
        return refuse(
            "You've reached today's calorie target, so I won't suggest more food. If you're genuinely hungry, "
            "listen to your body; a doctor or dietitian can help if this keeps happening."
        )
    foods = pick_foods(
        d.catalog,
        profile.diet,
        profile.allergies,
        remaining=remaining,
        meal_type=meal_type,
        high_protein=high_protein,
        low_carb=low_carb,
        exclude=await d.memory.disliked_food_ids(user),
    )
    if not foods:
        return refuse("I couldn't find a catalogue food that fits your diet, allergies and remaining calories.")
    return reply(
        view.suggestions_text(foods, remaining.calories if remaining else None, high_protein, low_carb),
        suggestions=[f.id for f in foods],
    )
