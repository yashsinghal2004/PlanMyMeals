"""Correcting a logged entry ("actually it was 3 rotis", "change the biryani to chicken curry"), in code."""

from __future__ import annotations

import re
from dataclasses import dataclass

from planmymeals.retrieval.hybrid import resolve
from planmymeals.services.tracking import MAX_SERVINGS, MIN_SERVINGS, TrackingService, to_servings

_NUMBERS = {"half": 0.5, "a": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0}
_N = r"(?P<n>\d+(?:\.\d+)?|half|one|two|three|four|five|six)"
_UNIT = r"(?:(?P<unit>g|grams?|kg|ml|bowls?|cups?|pieces?|servings?|plates?|glass(?:es)?)\s+(?:of\s+)?)?"
_QUANTITY = [
    re.compile(
        rf"^(?:actually|sorry|correction)[,:]?\s+(?:it\s+was|it's|i\s+had|i\s+ate|make\s+(?:it|that))\s+"
        rf"{_N}\s*{_UNIT}(?P<food>[a-z ]+?)(?:,?\s+(?:not|instead).*)?$"
    ),
    re.compile(rf"^(?:change|update|correct|make)\s+(?:the\s+|my\s+)?(?P<food>[a-z ]+?)\s+to\s+{_N}\s*{_UNIT}$"),
]
_SWAP = re.compile(
    r"^(?:(?:actually|sorry|correction)[,:]?\s+)?(?:replace|change|swap|correct)\s+(?:the\s+|my\s+)?"
    r"(?P<food>[a-z ]+?)\s+(?:with|to|for)\s+(?P<new>[a-z ]+)$"
)


@dataclass(frozen=True)
class Correction:
    food: str
    quantity: float | None = None
    unit: str | None = None
    new_food: str | None = None


def parse_correction(message: str) -> Correction | None:
    text = " ".join(message.lower().split()).strip(" .!")
    for pattern in _QUANTITY:
        if m := pattern.match(text):
            n = m.group("n")
            unit = m.group("unit")
            return Correction(m.group("food").strip(), _NUMBERS.get(n) or float(n), unit and unit.rstrip("s"))
    if m := _SWAP.match(text):
        return Correction(m.group("food").strip(), new_food=m.group("new").strip())
    return None


async def apply_correction(tracking: TrackingService, user_id: str, fix: Correction) -> str | None:
    """Returns what happened, or None when no logged entry today matches (so it is not a correction)."""
    entry = await tracking.find_entry(user_id, fix.food)
    if entry is None:
        return None
    food = tracking.catalog.get(entry.food_id)
    if fix.new_food:
        found = resolve(await tracking.retriever.search(fix.new_food, k=6))
        if found.status != "resolved" or found.best is None:
            names = ", ".join(h.food.name for h in found.hits[:3])
            hint = f" Did you mean one of: {names}?" if names else ""
            return f'I changed nothing: "{fix.new_food}" isn\'t one clear catalogue food.{hint}'
        food = found.best.food
        servings = entry.servings
    else:
        if food is None or fix.quantity is None:
            return "I changed nothing: that food is no longer in the catalogue."
        servings = to_servings(food, fix.quantity, fix.unit, fix.food)
        if not MIN_SERVINGS <= servings <= MAX_SERVINGS:
            return "I changed nothing: that quantity is out of range."
    updated = await tracking.update(user_id, entry.id, servings=servings, food=food)
    if updated is None:
        return "I changed nothing: that entry no longer exists."
    return (
        f"Corrected: {entry.servings:g} x {entry.food_name} is now {updated.servings:g} x {updated.food_name} "
        f"({updated.macros.calories:.0f} kcal)."
    )
