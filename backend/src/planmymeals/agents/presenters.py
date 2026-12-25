"""Turns structured results into user-facing text. All numbers come from code, never an LLM."""

from __future__ import annotations

from collections.abc import Sequence

from planmymeals.domain.models import (
    FIELD_LABELS,
    FoodItem,
    MealPlan,
    Profile,
    ResolvedItem,
    Targets,
)
from planmymeals.domain.safety import CONDITION_LABELS, DISCLAIMER
from planmymeals.services.tracking import DaySummary

HELP_TEXT = (
    "Here's what I can do:\n"
    "- Tell me about yourself (e.g. \"I'm 28, male, 80 kg, 178 cm, moderately active, want to lose "
    "weight, vegetarian, allergic to peanuts\") and I'll compute your calorie and macro targets.\n"
    '- Say "make me a meal plan" for a verified one-day plan that respects your diet and allergies.\n'
    '- Log food in plain English: "I had 2 rotis and dal for lunch".\n'
    '- Ask "how am I doing today?", "what did I eat yesterday?" or "how was my week?" for your progress.\n'
    '- Ask for ideas ("a high protein snack", "what can I eat with 300 calories left?"), compare foods '
    '("paneer vs tofu"), or ask about BMI, protein needs, fasting or keto.\n'
    "- Tell me what you dislike or any health condition and I'll remember it; ask \"what do you remember about "
    'me?" to see it, or say "forget my dislikes" to remove it.\n\n' + DISCLAIMER
)


def ask_missing(missing: Sequence[str]) -> str:
    wanted = [FIELD_LABELS[f] for f in missing[:3]]
    joined = ", ".join(wanted[:-1]) + (" and " if len(wanted) > 1 else "") + wanted[-1]
    return f"To continue I still need {joined}."


def targets_text(t: Targets) -> str:
    lines = [
        f"Your daily targets: {t.calories} kcal | protein {t.protein_g} g | carbs {t.carbs_g} g | fat {t.fat_g} g",
        f"(BMR {t.bmr} kcal, maintenance {t.tdee} kcal)",
    ]
    lines += [f"Note: {a}" for a in t.adjustments]
    return "\n".join(lines)


def plan_text(plan: MealPlan) -> str:
    out = [targets_text(plan.targets), ""]
    for meal in plan.meals:
        out.append(f"{str(meal.meal_type).title()} ({meal.totals.calories:.0f} kcal)")
        for it in meal.items:
            out.append(
                f"  - {it.servings:g} x {it.name} [{it.serving}]  {it.macros.calories:.0f} kcal, "
                f"P{it.macros.protein_g:g} C{it.macros.carbs_g:g} F{it.macros.fat_g:g}"
            )
    t = plan.totals
    out += [
        "",
        f"Day total: {t.calories:.0f} kcal ({plan.calorie_error_pct:+.1f}% vs target) | "
        f"P {t.protein_g:g} g | C {t.carbs_g:g} g | F {t.fat_g:g} g",
        f"Verified against your diet and allergies (source: {plan.source}).",
    ]
    out += [f"Note: {n}" for n in plan.notes]
    return "\n".join(out)


def options_text(query: str, options: Sequence[FoodItem]) -> str:
    lines = [f'By "{query}" did you mean:']
    for i, f in enumerate(options, start=1):
        lines.append(f"  {i}. {f.name} ({f.serving}, {f.macros.calories:.0f} kcal)")
    lines += ["", 'Reply with a number, or say "skip".']  # blank line: not part of the last option
    return "\n".join(lines)


def logged_text(items: Sequence[ResolvedItem], not_found: Sequence[str], day: DaySummary, label: str = "Today") -> str:
    lines = []
    if items:
        lines.append("Logged:")
        for i in items:
            lines.append(f"  - {i.servings:g} x {i.food.name} ({str(i.meal_type)}): {i.macros.calories:.0f} kcal")
    if not_found:
        lines.append("I couldn't find: " + ", ".join(not_found) + ". Try a simpler name.")
    lines.append("")
    lines.append(progress_text(day, label))
    return "\n".join(lines)


def progress_text(day: DaySummary, label: str = "Today") -> str:
    t, tg = day.totals, day.targets
    if not day.entries:
        return f'Nothing logged {label.lower()} yet. Tell me what you ate, e.g. "I had eggs and toast for breakfast".'
    if tg is None:
        return (
            f"{label} so far: {t.calories:.0f} kcal | P {t.protein_g:g} g | C {t.carbs_g:g} g | "
            f"F {t.fat_g:g} g. Share your profile and I'll compare this to your targets."
        )
    r = day.remaining
    assert r is not None
    status = f"{r.calories:.0f} kcal left" if r.calories >= 0 else f"{-r.calories:.0f} kcal over"
    return (
        f"{label}: {t.calories:.0f} / {tg.calories} kcal ({status}) | "
        f"protein {t.protein_g:g}/{tg.protein_g} g | carbs {t.carbs_g:g}/{tg.carbs_g} g | "
        f"fat {t.fat_g:g}/{tg.fat_g} g"
    )


def food_info_text(food: FoodItem, profile_flags: Sequence[str]) -> str:
    m = food.macros
    allergens = (
        f" Contains: {', '.join(sorted(a.value for a in food.allergens))}."
        if food.allergens
        else " No common allergens listed."
    )
    if not food.allergens_known:
        allergens = " Allergens: unknown."
    lines = [
        f"{food.name} ({food.serving}): {m.calories:.0f} kcal | protein {m.protein_g:g} g | "
        f"carbs {m.carbs_g:g} g | fat {m.fat_g:g} g",
        f"Diet label: {food.diet.value}.{allergens}",
    ]
    lines += [f"Heads-up: {f}" for f in profile_flags]
    lines.append(
        f"Source: {food.source}."
        if food.verified
        else "Sample values, not verified; ingredients are not checked, so this cannot rule out an allergen."
    )
    return "\n".join(lines)


def food_options_text(query: str, foods: Sequence[FoodItem]) -> str:
    lines = [f'"{query}" matches several foods:']
    lines += [
        f"  - {f.name} ({f.serving}): {f.macros.calories:.0f} kcal, protein {f.macros.protein_g:g} g" for f in foods
    ]
    return "\n".join(lines) + "\nAsk about one by name for the full breakdown."


def suggestions_text(
    foods: Sequence[FoodItem], remaining_kcal: float | None, high_protein: bool, low_carb: bool = False
) -> str:
    head = "Ideas that fit your diet and allergies"
    head += f" and your {remaining_kcal:.0f} kcal left" if remaining_kcal is not None else ""
    head += " (highest protein first)" if high_protein else " (lowest carbs first)" if low_carb else ""
    lines = [head + ":"]
    lines += [
        f"  - {f.name} ({f.serving}): {f.macros.calories:.0f} kcal, protein {f.macros.protein_g:g} g, "
        f"carbs {f.macros.carbs_g:g} g, fat {f.macros.fat_g:g} g"
        for f in foods
    ]
    return "\n".join(lines) + '\nSay "I had <food>" to log one.'


OUT_OF_SCOPE_TEXT = (
    "That's outside what I can answer reliably. I can: compute your calorie and macro targets, build a verified "
    "one-day meal plan, look up foods in my catalogue, suggest what fits your remaining calories, and track what "
    'you eat. Try "make me a meal plan" or "how many calories are in dal tadka?". For medical questions, please ask '
    "a doctor or registered dietitian."
)


def multi_day_plan_text(plans: Sequence[MealPlan]) -> str:
    """Compact multi-day view: targets once, then one block per day."""
    out = [targets_text(plans[0].targets), ""]
    for n, plan in enumerate(plans, start=1):
        t = plan.totals
        out.append(f"Day {n}: {t.calories:.0f} kcal ({plan.calorie_error_pct:+.1f}% vs target) | P {t.protein_g:g} g")
        for meal in plan.meals:
            foods = ", ".join(f"{it.servings:g} x {it.name}" for it in meal.items)
            out.append(f"  {str(meal.meal_type).title()} ({meal.totals.calories:.0f} kcal): {foods}")
        out.append("")
    out.append("Every day is filtered by your diet and listed allergens. Sample values: check ingredients yourself.")
    return "\n".join(out)


def protein_check_text(eaten_g: float, target_g: int) -> str:
    pct = eaten_g / target_g * 100 if target_g else 0
    line = f"Protein check: {eaten_g:g} g of your {target_g} g target ({pct:.0f}%)."
    if pct < 90:
        return line + ' A bit short so far; ask me for "a high protein snack" to close the gap.'
    if pct > 130:
        return line + " That's above target, which is fine unless a doctor has told you to limit protein."
    return line + " You're on track."


def week_text(days: Sequence[DaySummary], targets: Targets | None) -> str:
    logged = [d for d in days if d.entries]
    if not logged:
        return 'Nothing logged in the last 7 days yet. Tell me what you ate, e.g. "I had eggs and toast for breakfast".'
    n = len(logged)
    avg = sum(d.totals.calories for d in logged) / n
    protein = sum(d.totals.protein_g for d in logged) / n
    lines = [
        f"Last 7 days: you logged {n} day{'s' if n != 1 else ''}. "
        f"Average on logged days: {avg:.0f} kcal, protein {protein:.0f} g."
    ]
    if targets:
        diff = avg - targets.calories
        lines.append(
            f"That's {abs(diff):.0f} kcal {'above' if diff > 0 else 'below'} "
            f"your {targets.calories} kcal target on average."
        )
    for d in days:
        lines.append(f"  {d.date:%a %d %b}: " + (f"{d.totals.calories:.0f} kcal" if d.entries else "nothing logged"))
    return "\n".join(lines)


def compare_text(a: FoodItem, b: FoodItem) -> str:
    def per100(f: FoodItem, value: float) -> float:
        return value * 100 / f.serving_g if f.serving_g else value

    def row(label: str, va: float, vb: float, unit: str) -> str:
        return f"  {label}: {va:g}{unit} vs {vb:g}{unit}"

    ma, mb = a.macros, b.macros
    lines = [
        f"{a.name} ({a.serving}) vs {b.name} ({b.serving})",
        "Per serving:",
        row("calories", round(ma.calories), round(mb.calories), " kcal"),
        row("protein", ma.protein_g, mb.protein_g, " g"),
        row("carbs", ma.carbs_g, mb.carbs_g, " g"),
        row("fat", ma.fat_g, mb.fat_g, " g"),
        "Per 100 g (a fairer like-for-like comparison):",
        row("calories", round(per100(a, ma.calories)), round(per100(b, mb.calories)), " kcal"),
        row("protein", round(per100(a, ma.protein_g), 1), round(per100(b, mb.protein_g), 1), " g"),
    ]
    pa, pb = per100(a, ma.protein_g), per100(b, mb.protein_g)
    if abs(pa - pb) >= 0.5:
        lines.append(f"{(a if pa > pb else b).name} has more protein per 100 g.")
    ca, cb = per100(a, ma.calories), per100(b, mb.calories)
    if abs(ca - cb) >= 10:
        lines.append(f"{(a if ca < cb else b).name} has fewer calories per 100 g.")
    lines.append("Diet labels: " + f"{a.name} is {a.diet.value}, {b.name} is {b.diet.value}.")
    return "\n".join(lines)


def memory_text(profile: Profile, snapshot: dict[str, list[str]]) -> str:
    bits = []
    if profile.age:
        bits.append(f"age {profile.age}")
    if profile.sex:
        bits.append(str(profile.sex))
    if profile.weight_kg:
        bits.append(f"{profile.weight_kg:g} kg")
    if profile.height_cm:
        bits.append(f"{profile.height_cm:g} cm")
    if profile.activity_level:
        bits.append(f"{profile.activity_level} activity")
    if profile.goal_type:
        bits.append(f"goal: {profile.goal_type}")
    bits.append(f"diet: {profile.diet}")
    lines = ["Here's what I have saved about you:", "  Profile: " + ", ".join(bits)]
    lines.append("  Allergies: " + (", ".join(a.value for a in profile.allergies) or "none"))
    lines.append(
        "  Health conditions: " + (", ".join(CONDITION_LABELS.get(c, c) for c in snapshot["conditions"]) or "none")
    )
    lines.append("  Foods you dislike: " + (", ".join(snapshot["dislikes"]) or "none"))
    lines.append('You can say "forget my dislikes", "forget my conditions", or "forget everything" any time.')
    return "\n".join(lines)
