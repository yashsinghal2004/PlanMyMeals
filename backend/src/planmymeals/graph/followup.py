"""Conversation memory: resolve short follow-ups against what the user and assistant were just talking about.

"what about tofu?" after a food question, "make it 5 days" after a plan, "another one" after suggestions, and
"how much protein does it have?" all mean nothing on their own. Rewriting them into a standalone request keeps
every downstream component (rule-based or LLM) stateless and testable."""

from __future__ import annotations

import re
from typing import Any

_I = re.IGNORECASE
_MEAL_WORD = re.compile(r"^(?:for\s+)?(breakfast|brunch|lunch|dinner|supper|snacks?)$", _I)
_DAY_COUNT = r"(\d{1,2}|two|three|four|five|six|seven)[- ]days?"
_DAYS_PHRASE = re.compile(rf"^(?:for\s+)?(?:{_DAY_COUNT}|(?:a|the|this)\s+week|week(?:ly)?)$", _I)
_LEAD = re.compile(r"^\s*(?:and\s+|ok(?:ay)?,?\s+|so\s+)?(?:what|how)\s+about\s+(?P<x>.+?)\s*[?.!]*$", _I)
_AND_Q = re.compile(r"^\s*and\s+(?P<x>[^?]+?)\s*\?\s*$", _I)
_MORE = re.compile(
    r"^\s*(?:(?:show|give)(?: me)?\s+)?(?:another(?: one)?|something else|more(?: options| ideas)?|"
    r"other options|different (?:ones?|options))\s*[?.!]*$",
    _I,
)
_PRONOUN = re.compile(r"\b(it|that|this|those|them|these)\b", _I)
_FOOD_QUESTION = re.compile(
    r"\b(calories?|kcal|protein|carbs?|fat|macros|vegan|vegetarian|gluten|dairy|healthy|fattening|nutrition|sugar)\b",
    _I,
)
_MAKE_IT = re.compile(r"^\s*(?:make|do|change) it\s+(?P<x>.+?)\s*[?.!]*$", _I)
_DAYS_ONLY = re.compile(rf"^\s*(?:and\s+)?(?:for\s+)?(?:{_DAY_COUNT}|(?:a|the|this)\s+week)\s*[?.!]*$", _I)
_WORDS = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7"}
_QUIET = {"out_of_scope", "smalltalk", "help", "clarify", "memory", "forget"}


def _days(text: str) -> str | None:
    if m := re.search(_DAY_COUNT, text, _I):
        token = m.group(1).lower()
        return _WORDS.get(token, token)
    if re.search(r"\b(?:a|the|this)\s+week\b|\bweek(?:ly)?\b", text, _I):
        return "7"
    return None


def resolve_followup(message: str, ctx: dict[str, Any] | None) -> tuple[str, bool]:
    """Returns (standalone message, whether the user asked for "more" of the last suggestions)."""
    text = message.strip()
    if not ctx or not text or len(text.split()) > 10:
        return message, False
    last = ctx.get("intent")

    if _MORE.match(text) and last == "suggest" and ctx.get("suggest_msg"):
        return str(ctx["suggest_msg"]), True

    if last == "meal_plan":
        n = _days(text) if (_DAYS_ONLY.match(text) or (m := _MAKE_IT.match(text)) and _days(m.group("x"))) else None
        if n:
            return f"make me a {n} day meal plan", False
        if (m := _MAKE_IT.match(text)) and re.fullmatch(r"(vegan|vegetarian)", m.group("x").strip(), _I):
            days = ctx.get("days", 1)
            return f"I'm {m.group('x').strip().lower()}. make me a {days} day meal plan", False

    lead = _LEAD.match(text) or _AND_Q.match(text)
    if lead:
        x = lead.group("x").strip()
        meal = _MEAL_WORD.match(x)
        if last == "suggest" and meal:
            return f"what can I eat for {meal.group(1)}?", False
        if last == "meal_plan" and _DAYS_PHRASE.match(x) and (n := _days(x)):
            return f"make me a {n} day meal plan", False
        looks_like_food = not re.search(r"\d", x) and len(x.split()) <= 4 and not meal and not _DAYS_PHRASE.match(x)
        if last in {"food_info", "compare"} and looks_like_food:
            return f"how many calories are in {x}?", False

    if last == "food_info" and ctx.get("food") and _PRONOUN.search(text) and _FOOD_QUESTION.search(text):
        return _PRONOUN.sub(str(ctx["food"]), text, count=1), False
    return message, False


def next_context(ctx: dict[str, Any] | None, intent: str, effective: str, data: dict | None) -> dict[str, Any] | None:
    """What we were just talking about, kept small and only for intents that follow-ups can refer to."""
    if not intent or intent in _QUIET or intent.startswith("safety:"):
        return ctx
    new = dict(ctx or {})
    new["intent"] = intent
    data = data or {}
    if intent == "food_info" and data.get("food"):
        new["food"] = data["food"]["name"]
    elif intent == "suggest":
        new["suggest_msg"] = effective
        new["shown"] = list(data.get("suggestions", []))
    elif intent == "meal_plan" and data.get("plans"):
        new["days"] = len(data["plans"])
    return new
