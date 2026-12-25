"""Food logging and progress."""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from planmymeals.agents import presenters as view
from planmymeals.agents.corrections import Correction, apply_correction
from planmymeals.core.scope import current
from planmymeals.domain.models import MealItemIn, MealType
from planmymeals.tools._common import refuse, reply

_WATER = ("water", "plain water", "drinking water", "mineral water")


class FoodEaten(BaseModel):
    name: str = Field(description="the food as the user said it, e.g. 'roti', 'dal makhani'")
    quantity: float | None = Field(default=None, description="number or amount, if stated")
    unit: str | None = Field(default=None, description="unit, if stated (piece, cup, bowl, g, tbsp...)")
    meal_type: MealType | None = Field(default=None, description="breakfast|lunch|dinner|snack if stated")


@tool
async def log_meal(items: list[FoodEaten], day: Literal["today", "yesterday"] = "today") -> str:
    """Log foods the user ate. Foods are matched to the verified catalogue by code. Items that match clearly are saved;
    ambiguous ones come back as options to ask the user about (then call log_meal again with the chosen name); unknown
    foods are reported, never guessed."""
    user, d = current()
    foods = [i for i in items if i.name.strip().lower() not in _WATER]
    if not foods:
        return reply("Water has no calories, so there is nothing to log." if items else "What did you eat?")
    res = await d.tracking.resolve([MealItemIn(**i.model_dump()) for i in foods])
    offset = 1 if day == "yesterday" else 0
    when = d.tracking.clock().date() - timedelta(days=offset)
    if res.resolved:
        await d.tracking.log(user, res.resolved, when)
    if res.ambiguous:  # saved server-side: the user's answer is applied by code, so it is not logged twice
        await d.tracking.ask(user, res.ambiguous, when)
    summary = await d.tracking.day_summary(user, when, await d.profiles.targets(user))
    text = (
        view.logged_text(res.resolved, res.not_found, summary, "Yesterday" if offset else "Today")
        if (res.resolved or res.not_found)
        else ""
    )
    questions = [view.options_text(a.query, a.options) for a in res.ambiguous]
    return reply(
        "\n\n".join(x for x in [text, *questions] if x) or "Nothing was logged.",
        logged=len(res.resolved),
        not_found=res.not_found,
        needs_choice=[{"query": a.query, "options": [o.name for o in a.options]} for a in res.ambiguous],
        changed=["log"] if res.resolved else [],
    )


@tool
async def get_progress(period: Literal["today", "yesterday", "week"] = "today") -> str:
    """Calories and macros eaten versus the user's targets for today, yesterday or the last 7 days."""
    user, d = current()
    targets = await d.profiles.targets(user)
    today = d.tracking.clock().date()
    if period == "week":
        week = [await d.tracking.day_summary(user, today - timedelta(days=i), targets) for i in range(6, -1, -1)]
        return reply(view.week_text(week, targets))
    offset = 1 if period == "yesterday" else 0
    day = await d.tracking.day_summary(user, today - timedelta(days=offset), targets)
    return reply(view.progress_text(day, "Yesterday" if offset else "Today"))


@tool
async def undo_last_log() -> str:
    """Remove the user's most recent food log entry from today."""
    user, d = current()
    last, already = await d.tracking.undo_last(user)
    if last is None:
        return reply("There's nothing logged today to undo.")
    if already:
        return reply(f"Already removed {last.food_name} for this message. Send undo again to remove another.")
    return reply(
        f"Removed {last.servings:g} x {last.food_name} ({last.macros.calories:.0f} kcal) from today's log.",
        changed=["log"],
    )


@tool
async def correct_log(
    food: str,
    quantity: float | None = None,
    unit: str | None = None,
    new_food: str | None = None,
) -> str:
    """Fix an entry logged today instead of logging it again. `food` is what is logged now (e.g. "roti"). Give the
    corrected `quantity` (with `unit` if the user said one), or `new_food` if it was a different dish."""
    user, d = current()
    done = await apply_correction(d.tracking, user, Correction(food, quantity, unit, new_food))
    if done is None:
        return refuse(f'I changed nothing: there is no "{food}" in today\'s log.')
    return reply(done, changed=["log"] if done.startswith("Corrected") else [])
