"""Constraint-aware meal planning. Pure and deterministic given a seed.

Design: an LLM may *propose* foods, but only from a candidate pool that has already been
filtered for diet + allergens. Portion sizes are solved by code, and `verify_plan` re-checks
every hard constraint. If the proposal is unusable the planner falls back to a fully
algorithmic selection, which cannot violate constraints by construction."""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence

from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import (
    Allergen,
    Diet,
    FoodItem,
    Macros,
    MealPlan,
    MealType,
    PlanItem,
    PlanMeal,
    Profile,
    Targets,
)
from planmymeals.retrieval.text import tokenize

MEAL_SHARES: dict[MealType, float] = {
    MealType.BREAKFAST: 0.25,
    MealType.LUNCH: 0.35,
    MealType.DINNER: 0.30,
    MealType.SNACK: 0.10,
}
MEAL_ORDER = (MealType.BREAKFAST, MealType.LUNCH, MealType.DINNER, MealType.SNACK)

# Which food categories can fill each slot of a meal (a simple "plate model").
_MAIN_SLOTS: list[frozenset[str]] = [
    frozenset({"grain", "dish"}),
    frozenset({"protein", "legume", "dish"}),
    frozenset({"vegetable", "dairy"}),
]
SLOTS: dict[MealType, list[frozenset[str]]] = {
    MealType.BREAKFAST: [
        frozenset({"grain", "dish"}),
        frozenset({"protein", "dairy", "legume", "beverage"}),
        frozenset({"fruit"}),
    ],
    MealType.LUNCH: _MAIN_SLOTS,
    MealType.DINNER: _MAIN_SLOTS,
    MealType.SNACK: [frozenset({"snack", "fruit", "beverage", "dairy"}), frozenset({"fruit", "snack"})],
}

MIN_SERVINGS, MAX_SERVINGS, STEP = 0.5, 3.0, 0.25
MAX_ITEMS_PER_MEAL = 4
CALORIE_TOLERANCE = 0.10
PROTEIN_CEILING = 1.25  # plans may exceed the protein target by up to 25% before being penalised
FAT_PENALTY = 0.9  # selection-time penalty on foods with >30% of energy from fat
FAT_CEILING = 1.2
FAT_WEIGHT = 0.25
PROTEIN_WEIGHT = 0.35  # how strongly protein shortfall is penalised relative to calorie error


# Main ingredients used to keep a day's menu varied (no paneer in three meals out of four).
MAIN_INGREDIENTS = frozenset(
    [
        "paneer",
        "chicken",
        "egg",
        "dal",
        "rice",
        "fish",
        "tofu",
        "potato",
        "mutton",
        "chickpea",
        "chana",
        "rajma",
        "oat",
        "yogurt",
        "curd",
        "prawn",
        "salmon",
    ]
)


def _protein_density(food: FoodItem) -> float:
    return 4 * food.macros.protein_g / max(food.macros.calories, 1.0)


def _quality(food: FoodItem) -> float:
    """How well a food serves a balanced diet: rewards protein and carbs, penalises very fatty foods."""
    kcal = max(food.macros.calories, 1.0)
    protein, carbs, fat = (
        4 * food.macros.protein_g / kcal,
        4 * food.macros.carbs_g / kcal,
        9 * food.macros.fat_g / kcal,
    )
    return protein + 0.35 * carbs - FAT_PENALTY * max(0.0, fat - 0.30)


def _families(food: FoodItem) -> set[str]:
    return {f"fam:{t}" for t in tokenize(" ".join(food.names)) if t in MAIN_INGREDIENTS}


def _capacity(foods: Sequence[FoodItem]) -> tuple[float, float]:
    """Smallest and largest calories a set of foods can deliver within serving bounds."""
    total = sum(f.macros.calories for f in foods)
    return total * MIN_SERVINGS, total * MAX_SERVINGS


def select_algorithmic(
    pool: Sequence[FoodItem], meal_type: MealType, rng: random.Random, used: set[str], target_kcal: float
) -> list[FoodItem]:
    """Pick one food per plate slot (protein-dense, varied across the day), then make sure the
    selection can actually reach the calorie target within realistic portion sizes."""
    chosen: list[FoodItem] = []
    skip_next_main = False
    for idx, categories in enumerate(SLOTS[meal_type]):
        if skip_next_main and idx == 1 and meal_type in (MealType.LUNCH, MealType.DINNER):
            skip_next_main = False
            continue
        taken = {f.id for f in chosen}
        blocked = used | {fam for f in chosen for fam in _families(f)}
        slot_pool = [f for f in pool if f.category in categories and f.id not in taken]
        fresh = [f for f in slot_pool if f.id not in used and not (_families(f) & blocked)]
        slot_pool = fresh or [f for f in slot_pool if f.id not in used] or slot_pool
        if not slot_pool:
            continue
        pick = max(slot_pool, key=lambda f: _quality(f) + rng.random() * 0.2)
        chosen.append(pick)
        if idx == 0 and pick.category == "dish":
            skip_next_main = True  # a composed dish already covers the main
    if not chosen and pool:
        chosen.append(rng.choice(list(pool)))
    return ensure_capacity(chosen, pool, rng, used, target_kcal)


def ensure_capacity(
    chosen: list[FoodItem], pool: Sequence[FoodItem], rng: random.Random, used: set[str], target_kcal: float
) -> list[FoodItem]:
    """Make a food selection (algorithmic *or* LLM-proposed) able to hit the calorie target.

    Adds the most energy- and protein-rich unused safe food until the target is reachable, and drops
    the lowest-calorie item when even minimum portions would overshoot a small target."""
    chosen = list(chosen)
    while chosen and _capacity(chosen)[1] < target_kcal * 1.05 and len(chosen) < MAX_ITEMS_PER_MEAL:
        taken = {f.id for f in chosen}
        blocked = used | {fam for f in chosen for fam in _families(f)}
        extras = [f for f in pool if f.id not in taken]
        fresh = [f for f in extras if f.id not in used and not (_families(f) & blocked)]
        extras = fresh or [f for f in extras if f.id not in used] or extras
        if not extras:
            break
        chosen.append(max(extras, key=lambda f: f.macros.calories * (0.5 + max(_quality(f), 0.0)) + rng.random() * 20))
    while len(chosen) > 1 and _capacity(chosen)[0] > target_kcal:
        chosen.remove(min(chosen, key=lambda f: f.macros.calories))
    return chosen[:MAX_ITEMS_PER_MEAL]


def fit_portions(
    foods: Sequence[FoodItem], target_kcal: float, target_protein: float = 0.0, target_fat: float = 0.0
) -> list[float]:
    """Choose serving counts (0.25 steps, bounded) matching the calorie target, then nudge towards
    the protein target without sacrificing calorie accuracy."""
    if not foods:
        return []
    servings = [1.0] * len(foods)
    for _ in range(40):
        current = sum(f.macros.calories * s for f, s in zip(foods, servings, strict=True))
        if current <= 0 or abs(current - target_kcal) / target_kcal < 0.005:
            break
        scale = target_kcal / current
        servings = [min(MAX_SERVINGS, max(MIN_SERVINGS, s * scale)) for s in servings]
    servings = [round(s / STEP) * STEP for s in servings]

    def cost(vals: list[float]) -> float:
        kcal = sum(f.macros.calories * s for f, s in zip(foods, vals, strict=True))
        c = abs(kcal - target_kcal) / target_kcal
        if target_protein > 0:
            protein = sum(f.macros.protein_g * s for f, s in zip(foods, vals, strict=True))
            shortfall = max(0.0, target_protein - protein)
            overshoot = max(0.0, protein - PROTEIN_CEILING * target_protein)
            c += PROTEIN_WEIGHT * (shortfall + overshoot) / target_protein
        if target_fat > 0:
            fat = sum(f.macros.fat_g * s for f, s in zip(foods, vals, strict=True))
            c += FAT_WEIGHT * max(0.0, fat - FAT_CEILING * target_fat) / target_fat
        return c

    n = len(servings)
    moves: list[tuple[tuple[int, float], ...]] = [((i, d),) for i in range(n) for d in (-STEP, STEP)]
    moves += [
        ((i, di), (j, dj)) for i in range(n) for j in range(i + 1, n) for di in (-STEP, STEP) for dj in (-STEP, STEP)
    ]
    for _ in range(40):  # greedy refinement on the discrete grid (single and paired moves)
        best, best_cost = None, cost(servings)
        for move in moves:
            trial = list(servings)
            for i, d in move:
                trial[i] += d
            if all(MIN_SERVINGS <= v <= MAX_SERVINGS for v in trial):
                c = cost(trial)
                if c < best_cost - 1e-9:
                    best, best_cost = trial, c
        if best is None:
            break
        servings = best
    return servings


def _build_meal(meal_type: MealType, foods: Sequence[FoodItem], servings: Sequence[float]) -> PlanMeal:
    items, totals = [], Macros()
    for food, s in zip(foods, servings, strict=True):
        m = food.macros.scaled(s)
        totals = totals + m
        items.append(PlanItem(food_id=food.id, name=food.name, serving=food.serving, servings=s, macros=m.rounded()))
    return PlanMeal(meal_type=meal_type, items=items, totals=totals.rounded())


def _kcal(foods: Sequence[FoodItem], servings: Sequence[float]) -> float:
    return sum(f.macros.calories * s for f, s in zip(foods, servings, strict=True))


def _fit_day(
    selections: Mapping[MealType, Sequence[FoodItem]], targets: Targets, shares: Mapping[MealType, float]
) -> dict[MealType, list[float]]:
    """Fit each meal, then shift any day-level calorie gap onto the meals that still have headroom."""
    meal_kcal = {mt: targets.calories * shares[mt] for mt in selections}
    meal_protein = {mt: targets.protein_g * shares[mt] for mt in selections}
    meal_fat = {mt: targets.fat_g * shares[mt] for mt in selections}
    portions: dict[MealType, list[float]] = {}
    for _ in range(5):
        portions = {
            mt: fit_portions(foods, meal_kcal[mt], meal_protein[mt], meal_fat[mt]) for mt, foods in selections.items()
        }
        current = {mt: _kcal(selections[mt], portions[mt]) for mt in selections}
        gap = targets.calories - sum(current.values())
        if abs(gap) / targets.calories < 0.02:
            break
        headroom = {}
        for mt, foods in selections.items():
            lo, hi = _capacity(foods)
            headroom[mt] = max(0.0, hi - current[mt]) if gap > 0 else max(0.0, current[mt] - lo)
        total_room = sum(headroom.values())
        if total_room <= 0:
            break
        for mt in selections:
            meal_kcal[mt] = current[mt] + gap * headroom[mt] / total_room
    return portions


def build_plan(
    profile: Profile,
    targets: Targets,
    catalog: FoodCatalog,
    *,
    seed: int,
    proposal: Mapping[MealType, Sequence[str]] | None = None,
    avoid: Collection[str] = (),
) -> MealPlan:
    """`avoid` = food ids to prefer not repeating (e.g. yesterday's menu). Soft: safety filters always win."""
    rng = random.Random(seed)  # noqa: S311 - not cryptographic
    allergies = set(profile.allergies)
    notes: list[str] = []
    selections: dict[MealType, list[FoodItem]] = {}
    from_llm_flags: list[bool] = []
    used: set[str] = set(avoid)

    present = [mt for mt in MEAL_ORDER if catalog.allowed_for(profile.diet, allergies, mt)]
    for mt in MEAL_ORDER:
        if mt not in present:
            notes.append(f"No suitable {mt} foods for your diet/allergies; skipped.")
    total_share = sum(MEAL_SHARES[mt] for mt in present) or 1.0
    shares = {mt: MEAL_SHARES[mt] / total_share for mt in present}

    for meal_type in present:
        pool = catalog.allowed_for(profile.diet, allergies, meal_type)
        foods: list[FoodItem] = []
        if proposal and proposal.get(meal_type):
            pool_by_id = {f.id: f for f in pool}  # the hard filter: only safe foods survive
            seen: set[str] = set()
            for fid in proposal[meal_type]:
                if fid in pool_by_id and fid not in seen:
                    foods.append(pool_by_id[fid])
                    seen.add(fid)
            foods = foods[:MAX_ITEMS_PER_MEAL]
        from_llm = bool(foods)
        meal_target = targets.calories * shares[meal_type]
        if foods:
            foods = ensure_capacity(foods, pool, rng, used, meal_target)  # safe pool only
        else:
            foods = select_algorithmic(pool, meal_type, rng, used, meal_target)
        used.update(f.id for f in foods)
        used.update(fam for f in foods for fam in _families(f))
        selections[meal_type] = foods
        from_llm_flags.append(from_llm)

    portions = _fit_day(selections, targets, shares)
    meals = [_build_meal(mt, selections[mt], portions[mt]) for mt in selections]
    totals = Macros()
    for meal in meals:
        totals = totals + meal.totals
    error_pct = (totals.calories - targets.calories) / targets.calories * 100

    flags = from_llm_flags
    source = "llm" if flags and all(flags) else "llm+algorithm" if any(flags) else "algorithm"
    if abs(error_pct) > CALORIE_TOLERANCE * 100:
        notes.append(f"Plan is {error_pct:+.0f}% from your calorie target; your restrictions limit portion options.")
    return MealPlan(
        targets=targets,
        meals=meals,
        totals=totals.rounded(),
        calorie_error_pct=round(error_pct, 1),
        source=source,
        notes=notes,
    )


def verify_plan(plan: MealPlan, diet: Diet, allergies: Sequence[Allergen], catalog: FoodCatalog) -> list[str]:
    """Independent re-check of every hard constraint. Returns human-readable violations."""
    violations: list[str] = []
    banned = set(allergies)
    for meal in plan.meals:
        for item in meal.items:
            food = catalog.get(item.food_id)
            if food is None:
                violations.append(f"unknown food id {item.food_id}")
                continue
            if not food.is_allowed(diet, banned):
                violations.append(f"{food.name} violates diet/allergy constraints")
            if not MIN_SERVINGS <= item.servings <= MAX_SERVINGS:
                violations.append(f"{food.name} has unrealistic servings {item.servings}")
    return violations
