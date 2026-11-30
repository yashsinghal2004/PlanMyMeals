"""Turns structured results into user-facing text. All numbers come from code, never an LLM."""

from __future__ import annotations

from collections.abc import Sequence

from planmymeals.domain.models import (
    FIELD_LABELS,
    FoodItem,
    MealPlan,
    ResolvedItem,
    Targets,
)
from planmymeals.domain.safety import DISCLAIMER
from planmymeals.services.tracking import DaySummary

HELP_TEXT = (
    "Here's what I can do:\n"
    "- Tell me about yourself (e.g. \"I'm 28, male, 80 kg, 178 cm, moderately active, want to lose "
    "weight, vegetarian, allergic to peanuts\") and I'll compute your calorie and macro targets.\n"
    '- Say "make me a meal plan" for a verified one-day plan that respects your diet and allergies.\n'
    '- Log food in plain English: "I had 2 rotis and dal for lunch".\n'
    '- Ask "how am I doing today?" for your progress.\n\n' + DISCLAIMER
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
    lines.append('Reply with a number, or say "skip".')
    return "\n".join(lines)


def logged_text(items: Sequence[ResolvedItem], not_found: Sequence[str], day: DaySummary) -> str:
    lines = []
    if items:
        lines.append("Logged:")
        for i in items:
            lines.append(f"  - {i.servings:g} x {i.food.name} ({str(i.meal_type)}): {i.macros.calories:.0f} kcal")
    if not_found:
        lines.append("I couldn't find: " + ", ".join(not_found) + ". Try a simpler name.")
    lines.append("")
    lines.append(progress_text(day))
    return "\n".join(lines)


def progress_text(day: DaySummary) -> str:
    t, tg = day.totals, day.targets
    if not day.entries:
        return 'Nothing logged today yet. Tell me what you ate, e.g. "I had eggs and toast for breakfast".'
    if tg is None:
        return (
            f"Today so far: {t.calories:.0f} kcal | P {t.protein_g:g} g | C {t.carbs_g:g} g | "
            f"F {t.fat_g:g} g. Share your profile and I'll compare this to your targets."
        )
    r = day.remaining
    assert r is not None
    status = f"{r.calories:.0f} kcal left" if r.calories >= 0 else f"{-r.calories:.0f} kcal over"
    return (
        f"Today: {t.calories:.0f} / {tg.calories} kcal ({status}) | "
        f"protein {t.protein_g:g}/{tg.protein_g} g | carbs {t.carbs_g:g}/{tg.carbs_g} g | "
        f"fat {t.fat_g:g}/{tg.fat_g} g"
    )
