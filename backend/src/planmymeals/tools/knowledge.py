"""Vetted nutrition knowledge: fixed, reviewed answers, never free-form model advice."""

from __future__ import annotations

from langchain_core.tools import tool

from planmymeals.core.scope import current
from planmymeals.domain import knowledge
from planmymeals.domain.nutrition import compute_targets
from planmymeals.tools._common import reply


@tool
async def nutrition_knowledge(topic: knowledge.Topic) -> str:
    """Vetted answers for: weight_loss (how to lose fat / what should I do, built from the user's own targets),
    healthy_weight (the weight range for their height), bmi, protein_need, intermittent_fasting, keto, detox,
    hydration, exercise. Use for those topics only; anything else about diets or health is out of scope. The
    result is shown to the user as a card, so do not repeat it."""
    user, d = current()
    profile = await d.profiles.get(user)
    targets = compute_targets(profile) if profile.is_complete else None
    return reply(knowledge.answer(topic, profile, targets, await d.memory.conditions(user)), topic=topic.value)
