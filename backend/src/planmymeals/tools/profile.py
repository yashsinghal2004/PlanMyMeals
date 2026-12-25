"""Profile and targets."""

from __future__ import annotations

from langchain_core.tools import tool

from planmymeals.agents import presenters as view
from planmymeals.core.scope import current
from planmymeals.domain.models import ActivityLevel, Allergen, Diet, GoalType, Sex
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.units import feet_inches_to_cm, lb_to_kg
from planmymeals.tools._common import reply


@tool
async def get_profile() -> str:
    """Read the user's saved profile (age, sex, weight, height, activity, goal, diet, allergies) and which fields are
    still missing. For your own use: the result is not shown to the user."""
    user, d = current()
    p = await d.profiles.get(user)
    return reply(
        "Profile read.",
        show=False,
        profile=p.model_dump(mode="json"),
        complete=p.is_complete,
        missing=p.missing_fields,
    )


@tool
async def update_profile(
    age: int | None = None,
    sex: Sex | None = None,
    weight_kg: float | None = None,
    height_cm: float | None = None,
    activity_level: ActivityLevel | None = None,
    goal_type: GoalType | None = None,
    goal_weight_kg: float | None = None,
    diet: Diet | None = None,
    allergies: list[Allergen] | None = None,
    weight_lb: float | None = None,
    goal_weight_lb: float | None = None,
    height_ft: float | None = None,
    height_in: float | None = None,
) -> str:
    """Save profile details the user just told you. Pass ONLY fields the user stated, in the units they used: kg or
    weight_lb, height_cm or height_ft + height_in (5'11" is height_ft=5, height_in=11). Never convert units yourself:
    the tool does. activity_level: sedentary|light|moderate|very_active|extra_active. Returns the daily targets once
    the profile is complete, or what is still missing. Out-of-range values are rejected by code."""
    user, d = current()
    if weight_kg is None and weight_lb is not None:
        weight_kg = lb_to_kg(weight_lb)
    if goal_weight_kg is None and goal_weight_lb is not None:
        goal_weight_kg = lb_to_kg(goal_weight_lb)
    if height_cm is None and (height_ft is not None or height_in is not None):
        height_cm = feet_inches_to_cm(height_ft or 0, height_in or 0)
    updates: dict[str, object] = {
        k: v
        for k, v in dict(
            age=age,
            sex=sex,
            weight_kg=weight_kg,
            height_cm=height_cm,
            activity_level=activity_level,
            goal_type=goal_type,
            goal_weight_kg=goal_weight_kg,
            diet=diet,
            allergies=allergies,
        ).items()
        if v is not None and v != []
    }
    profile, rejected = await d.profiles.update(user, updates) if updates else (await d.profiles.get(user), {})
    parts = ["Got it, I've updated your profile." if updates and len(rejected) < len(updates) else "No changes saved."]
    parts += [f"I ignored {f.replace('_', ' ')}: {m}." for f, m in rejected.items()]
    parts.append(
        view.targets_text(compute_targets(profile)) if profile.is_complete else view.ask_missing(profile.missing_fields)
    )
    return reply(
        "\n".join(parts),
        complete=profile.is_complete,
        missing=profile.missing_fields,
        rejected=rejected,
        changed=["profile"] if len(rejected) < len(updates) else [],
    )


@tool
async def get_targets() -> str:
    """The user's daily calorie and macro targets (computed by code from the profile)."""
    user, d = current()
    profile = await d.profiles.get(user)
    if not profile.is_complete:
        return reply(
            "I can't compute targets yet. " + view.ask_missing(profile.missing_fields), missing=profile.missing_fields
        )
    t = compute_targets(profile)
    text = view.targets_text(t)
    if await d.memory.conditions(user):
        text += (
            "\nYou've told me about a health condition, so treat these as general numbers "
            "and confirm them with your care team."
        )
    return reply(text, targets=t.model_dump())
