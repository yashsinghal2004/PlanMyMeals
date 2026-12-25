"""Meal plans. The safety gate, allergen/diet filter and independent verifier all run inside PlanningService."""

from __future__ import annotations

from langchain_core.tools import tool

from planmymeals.agents import presenters as view
from planmymeals.core.scope import current
from planmymeals.domain.safety import DISCLAIMER, evaluate_plan_gate
from planmymeals.services.planning import MAX_PLAN_DAYS
from planmymeals.tools._common import refuse, reply


@tool
async def make_meal_plan(days: int = 1, max_kcal: float | None = None) -> str:
    """Build a code-checked meal plan (breakfast, lunch, dinner, snack) for 1-7 days that respects the user's diet,
    allergies and dislikes. `max_kcal` only if the user states their own daily calorie limit. Foods and portions are
    chosen by code, so never invent or alter the plan: relay `display`."""
    user, d = current()
    profile = await d.profiles.get(user)
    if conditions := await d.memory.conditions(user):  # checked first: no point asking for details we won't use
        return refuse(" ".join(evaluate_plan_gate(profile, conditions).reasons))
    if not profile.is_complete:
        return refuse(
            "I need a few details first. " + view.ask_missing(profile.missing_fields), missing=profile.missing_fields
        )
    wanted = max(1, days)
    outcome = await d.planning.generate(user, profile, min(wanted, MAX_PLAN_DAYS), max_kcal=max_kcal)
    if outcome.plan is None:
        return refuse(" ".join(outcome.blocked_reasons))
    text = view.multi_day_plan_text(outcome.plans) if len(outcome.plans) > 1 else view.plan_text(outcome.plan)
    notes = list(outcome.notes)
    if wanted > MAX_PLAN_DAYS:
        notes.append(f"I plan up to {MAX_PLAN_DAYS} days at a time, so here are {MAX_PLAN_DAYS}.")
    text += "\n\n" + DISCLAIMER + "".join(f"\nNote: {n}" for n in notes)
    return reply(text, days=len(outcome.plans), changed=["plan"])
