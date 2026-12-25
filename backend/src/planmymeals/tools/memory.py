"""What the assistant remembers about the user (food dislikes, health conditions). Visible and erasable."""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

from planmymeals.agents import presenters as view
from planmymeals.core.scope import current
from planmymeals.services.memory import CONDITION, DISLIKE, normalize_dislike
from planmymeals.tools._common import reply


@tool
async def remember_dislikes(foods: list[str]) -> str:
    """Remember foods the user says they dislike or won't eat, so plans and suggestions leave them out."""
    user, d = current()
    added = await d.memory.remember_dislikes(user, foods)
    stored = set(await d.memory.dislikes(user))
    unknown = [f for f in foods if normalize_dislike(f) not in stored]
    parts = [f"Noted: I'll leave out {', '.join(added)} from plans and suggestions."] if added else []
    if unknown:
        parts.append(f"I don't have {', '.join(unknown)} in my catalogue, so I can't filter it out yet.")
    return reply("\n".join(parts) or "Nothing new to remember.", changed=["memory"] if added else [])


@tool
async def show_memory() -> str:
    """What is saved about the user: profile, food dislikes and health conditions."""
    user, d = current()
    snapshot = await d.memory.snapshot(user)
    return reply(view.memory_text(await d.profiles.get(user), snapshot), memory=snapshot)


@tool
async def forget(scope: Literal["dislikes", "conditions", "all"]) -> str:
    """Forget the user's saved food dislikes, health conditions, or both. Profile and food log stay."""
    user, d = current()
    removed = await d.memory.forget(user, {"dislikes": DISLIKE, "conditions": CONDITION}.get(scope))
    if not removed:
        return reply("I didn't have anything like that saved.")
    text = f"Done, I've forgotten {removed} saved item{'s' if removed != 1 else ''}."
    if scope in ("conditions", "all"):
        text += (
            " I'll now treat you as having no medical conditions, so if that's not accurate, "
            "please check with your doctor before following any plan."
        )
    return reply(text, changed=["memory"])
