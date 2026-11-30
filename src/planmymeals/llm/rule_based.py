"""Offline analyzer: regex/heuristic implementation of the LLM port.

Used (a) as the automatic fallback when OpenAI is unavailable, (b) so the app runs with no API
key, and (c) to make the test-suite deterministic. It is intentionally conservative."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TypeVar

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    FoodItem,
    GoalType,
    MealType,
    Sex,
    Targets,
)
from planmymeals.llm.schemas import (
    Intent,
    MealItemExtract,
    MealProposal,
    PlanProposal,
    ProfileExtract,
    TurnAnalysis,
)

T = TypeVar("T")
_I = re.IGNORECASE
_LB_TO_KG = 0.45359237

_GOAL_CTX = re.compile(r"(target|goal|reach|get to|down to|up to|aim)[^\d.]{0,25}$", _I)

_ACTIVITY: list[tuple[ActivityLevel, re.Pattern[str]]] = [
    (ActivityLevel.EXTRA_ACTIVE, re.compile(r"extra active|extremely active|physical (job|labou?r)", _I)),
    (ActivityLevel.VERY_ACTIVE, re.compile(r"very active|intense (workout|training|exercise)|athlete|train daily", _I)),
    (ActivityLevel.MODERATE, re.compile(r"moderate(ly)?( active)?|exercise 3|workout 3|gym 3|3-5 (days|times)", _I)),
    (ActivityLevel.LIGHT, re.compile(r"light(ly)?( active| exercise| activity)?|exercise 1|walk daily", _I)),
    (ActivityLevel.SEDENTARY, re.compile(r"sedentary|desk job|little (or no )?exercise|inactive", _I)),
]

_GOALS: list[tuple[GoalType, re.Pattern[str]]] = [
    (GoalType.LOSE, re.compile(r"\b(lose|losing|loss|cutting|cut|slim|shed|fat loss|reduce weight|weight loss)\b", _I)),
    (GoalType.GAIN, re.compile(r"\b(gain|gaining|bulk|bulking|build muscle|muscle gain)\b", _I)),
    (GoalType.MAINTAIN, re.compile(r"\b(maintain|maintaining|maintenance|stay (the same|healthy))\b", _I)),
]

_ALLERGY_TRIGGER = re.compile(r"allerg|intoleran|avoid|can'?t (eat|have)|cannot (eat|have)|-free|\bfree\b|without", _I)
_ALLERGENS: dict[Allergen, re.Pattern[str]] = {
    Allergen.GLUTEN: re.compile(r"gluten|celiac|coeliac|wheat", _I),
    Allergen.DAIRY: re.compile(r"dairy|lactose|milk", _I),
    Allergen.PEANUTS: re.compile(r"peanut", _I),
    Allergen.NUTS: re.compile(r"\bnuts?\b|tree nut|almond|cashew|walnut", _I),
    Allergen.SOY: re.compile(r"\bsoy", _I),
    Allergen.EGG: re.compile(r"\beggs?\b", _I),
    Allergen.FISH: re.compile(r"\bfish\b", _I),
    Allergen.SHELLFISH: re.compile(r"shellfish|prawn|shrimp|crab", _I),
    Allergen.SESAME: re.compile(r"sesame", _I),
}

_HELP = re.compile(r"\b(help|what can you do|how does this work|commands)\b", _I)
_PLAN = re.compile(
    r"(meal|diet|food|eating)\s+plan|plan\s+(my|a|for|me)|what should i eat|"
    r"suggest\s+(me\s+)?(a\s+)?(meal|menu)|(create|make|generate|build)\b.*\bplan|\bmenu\b",
    _I,
)
_PROGRESS = re.compile(
    r"progress|how am i doing|summary|so far|calories (left|remaining)|what have i eaten|"
    r"today'?s (intake|total)|my (macros|intake)|how many calories",
    _I,
)
_LOG_VERB = re.compile(
    r"(?:\bi\s+(?:just\s+|also\s+|only\s+)?(?:had|ate|have had|eaten|drank|consumed)|\bate\b|\bhad\b|"
    r"\blog(?:ged)?\b|\badd(?:ed)?\b|\bconsumed\b)\s+(?P<rest>.+)",
    _I,
)
_MEAL_TYPE = re.compile(
    r"\b(?:for|as|at|in the|during)\s+(?:(?:my|a|an|the)\s+)?(breakfast|brunch|lunch|dinner|supper|snacks?)\b", _I
)
_TIME_WORDS = re.compile(r"\b(today|yesterday|just now|earlier|this morning|tonight|last night|a while ago)\b", _I)
_SPLIT = re.compile(r",|\band\b|&|\+|\bplus\b", _I)
_NUM_WORDS = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "half": 0.5,
    "couple of": 2.0,
}
_QTY = re.compile(
    r"^(?P<q>\d+/\d+|\d+(?:\.\d+)?|(?:a couple of|couple of|an|a|one|two|three|four|five|six|half)\b)\s*"
    r"(?P<u>(?:g|gm|gms|grams?|kg|ml|cups?|bowls?|plates?|pieces?|slices?|glass(?:es)?|"
    r"servings?|tbsp|tsp|handfuls?|scoops?|cobs?)\b)?\s*(?:of\s+)?(?P<name>.+)$",
    _I,
)
_JUNK = {"it", "them", "something", "food", "meal", "stuff", "nothing", "lot", "lots"}


def _num(token: str) -> float:
    token = token.lower()
    if token in _NUM_WORDS:
        return _NUM_WORDS[token]
    if "/" in token:
        a, b = token.split("/")
        return float(a) / float(b) if float(b) else 1.0
    return float(token)


def _first_by_position(options: list[tuple[T, re.Pattern[str]]], text: str) -> T | None:
    best: tuple[int, T] | None = None
    for value, pattern in options:
        m = pattern.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), value)
    return best[1] if best else None


def _extract_profile(text: str) -> ProfileExtract:
    p = ProfileExtract()

    if (
        (m := re.search(r"\b(\d{2})\s*(?:years?|yrs?|y\.?o\.?|yo)\b", text, _I))
        or (m := re.search(r"\bage[d]?\s*(?:is|of|:)?\s*(\d{2})\b", text, _I))
        or (m := re.search(r"\bi\s*(?:am|'m|’m)\s*(\d{2})\b(?!\s*(?:kg|cm|lb|k))", text, _I))
    ):
        p.age = int(m.group(1))

    if re.search(r"\b(female|woman|girl|lady)\b", text, _I):
        p.sex = Sex.FEMALE
    elif re.search(r"\b(male|man|boy|guy)\b", text, _I):
        p.sex = Sex.MALE

    for m in re.finditer(r"(\d{2,3}(?:\.\d+)?)\s*(kgs?|kilos?|kilograms?|lbs?|pounds?)\b", text, _I):
        value = float(m.group(1)) * (1.0 if m.group(2).lower().startswith("k") else _LB_TO_KG)
        if _GOAL_CTX.search(text[max(0, m.start() - 35) : m.start()]):
            p.goal_weight_kg = round(value, 1)
        elif p.weight_kg is None:
            p.weight_kg = round(value, 1)

    if m := re.search(r"\b(\d{3})\s*cm\b", text, _I):
        p.height_cm = float(m.group(1))
    elif m := re.search(r"\b([12](?:\.\d{1,2}))\s*m\b", text, _I):
        p.height_cm = round(float(m.group(1)) * 100, 1)
    elif m := re.search(r"\b(\d)\s*(?:'|ft|feet|foot)\s*(\d{1,2})?\s*(?:\"|in\b|inches)?", text, _I):
        feet, inches = int(m.group(1)), int(m.group(2) or 0)
        p.height_cm = round((feet * 12 + inches) * 2.54, 1)

    for level, pattern in _ACTIVITY:
        if pattern.search(text):
            p.activity_level = level
            break

    p.goal_type = _first_by_position(_GOALS, text)

    if re.search(r"\bnon[- ]?veg(etarian)?\b|\bomnivore\b|\beat (everything|meat)\b", text, _I):
        p.diet = Diet.OMNIVORE
    elif re.search(r"\bvegan\b", text, _I):
        p.diet = Diet.VEGAN
    elif re.search(r"\b(vegetarian|veggie|pure veg|veg)\b", text, _I):
        p.diet = Diet.VEGETARIAN

    if _ALLERGY_TRIGGER.search(text):
        p.allergies = [a for a, pat in _ALLERGENS.items() if pat.search(text)]
    return p


def _parse_chunk(chunk: str) -> tuple[str, float | None, str | None] | None:
    chunk = chunk.strip(" .!?;:-")
    chunk = re.sub(r"^(some|my|the)\s+", "", chunk, flags=_I)
    quantity: float | None = None
    unit: str | None = None
    for _ in range(2):  # handles "half a bowl of rice"
        m = _QTY.match(chunk)
        if not m:
            break
        q = _num(m.group("q"))
        quantity = q if quantity is None else quantity * q
        unit = m.group("u") or unit or None
        chunk = m.group("name").strip()
        if not re.match(r"^(a|an)\s+", chunk, _I):
            break
        chunk = "1 " + re.sub(r"^(a|an)\s+", "", chunk, flags=_I)  # "half a bowl of" -> 0.5 x "1 bowl of"
    name = chunk.strip(" .!?;:-")
    if len(name) < 2 or name.lower() in _JUNK:
        return None
    return name, quantity, unit.lower() if unit else None


def _extract_meal(text: str) -> list[MealItemExtract]:
    m = _LOG_VERB.search(text)
    if not m:
        return []
    rest = m.group("rest")
    meal_type: MealType | None = None
    if mt := _MEAL_TYPE.search(rest):
        word = mt.group(1).lower()
        meal_type = {
            "breakfast": MealType.BREAKFAST,
            "brunch": MealType.BREAKFAST,
            "lunch": MealType.LUNCH,
            "dinner": MealType.DINNER,
            "supper": MealType.DINNER,
        }.get(word, MealType.SNACK)
        rest = _MEAL_TYPE.sub("", rest)
    rest = _TIME_WORDS.sub("", rest)
    items = []
    for chunk in _SPLIT.split(rest):
        parsed = _parse_chunk(chunk)
        if parsed:
            name, qty, unit = parsed
            items.append(MealItemExtract(name=name, quantity=qty, unit=unit, meal_type=meal_type))
    return items


class RuleBasedLLM:
    name = "rule_based"

    async def analyze_turn(self, message: str, history: Sequence[str]) -> TurnAnalysis:  # noqa: ARG002
        text = message.strip()
        profile = _extract_profile(text)
        items = _extract_meal(text)
        has_profile = bool(profile.to_updates())

        if _HELP.search(text) and not has_profile:
            intent = Intent.HELP
        elif _PLAN.search(text):
            intent = Intent.MEAL_PLAN
        elif items and not (has_profile and not _MEAL_TYPE.search(text)):
            intent = Intent.LOG_MEAL
        elif _PROGRESS.search(text):
            intent = Intent.PROGRESS
        elif has_profile:
            intent = Intent.PROFILE_UPDATE
        else:
            intent = Intent.SMALLTALK
        return TurnAnalysis(
            intent=intent,
            profile=profile,
            meal_items=items if intent == Intent.LOG_MEAL else [],
        )

    async def propose_meals(
        self,
        candidates: Mapping[MealType, Sequence[FoodItem]],  # noqa: ARG002
        targets: Targets,  # noqa: ARG002
        diet: Diet,  # noqa: ARG002
        allergies: Sequence[Allergen],  # noqa: ARG002
    ) -> PlanProposal:
        # No opinion: the planner's deterministic algorithm builds the plan.
        return PlanProposal(meals=[MealProposal(meal_type=mt, food_ids=[]) for mt in candidates])
