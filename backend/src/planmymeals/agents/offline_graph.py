"""LangGraph workflow.

guard -> (pending clarification? resolve_choice) -> analyze -> apply_profile -> route
      -> {profile | plan | log | progress | help | smalltalk} -> finalize

State is checkpointed per user (thread_id = user_id) in SQLite, so clarification questions and
short-term conversation history survive restarts; durable domain data lives in the SQL database.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

from planmymeals.agents import presenters as view
from planmymeals.agents.followup import next_context, resolve_followup
from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain import knowledge
from planmymeals.domain.models import Allergen, Diet, FoodItem, Macros, MealItemIn, MealType, ResolvedItem
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.recommend import suggest_foods
from planmymeals.domain.safety import (
    CONDITION_LABELS,
    DISCLAIMER,
    detect_conditions,
    evaluate_plan_gate,
    medical_notes,
    screen_message,
)
from planmymeals.llm.base import LLMClient
from planmymeals.llm.schemas import Intent, Period, TurnAnalysis
from planmymeals.retrieval.hybrid import HybridRetriever, resolve
from planmymeals.services.memory import CONDITION, DISLIKE, MemoryService, normalize_dislike
from planmymeals.services.planning import MAX_PLAN_DAYS, PlanningService
from planmymeals.services.profile import ProfileService
from planmymeals.services.tracking import TrackingService, to_servings

log = logging.getLogger(__name__)
HISTORY_LIMIT = 20


def _append_trim(left: list[str] | None, right: list[str] | None) -> list[str]:
    return ((left or []) + (right or []))[-HISTORY_LIMIT:]


class ChatState(TypedDict, total=False):
    user_id: str
    message: str
    history: Annotated[list[str], _append_trim]  # persists across turns
    pending: dict | None  # persists: an unanswered clarification question
    context: dict | None  # persists: what we were just talking about, so follow-ups ("what about dinner?") resolve
    # --- per-turn fields (reset by the caller on every invocation) ---
    effective: str  # the message after follow-up resolution ("what about tofu?" -> "how many calories in tofu?")
    more: bool  # the user asked for "another/more" of the last suggestions
    analysis: dict | None
    notes: list[str]
    intent: str
    reply: str
    data: dict | None


@dataclass
class ChatResult:
    reply: str
    intent: str
    data: dict | None


_DAY_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_DAYS = re.compile(r"\b(\d{1,2}|two|three|four|five|six|seven)[- ]?days?\b", re.I)


def requested_days(message: str) -> int:
    """How many days of plan the user asked for ("3 day plan", "weekly plan"); 1 if unspecified."""
    if m := _DAYS.search(message):
        token = m.group(1).lower()
        return int(token) if token.isdigit() else _DAY_WORDS[token]
    if re.search(r"\b(fortnight|fortnightly|month|monthly)\b", message, re.I):
        return 30  # more than we plan at once: the caller caps it and says so
    if re.search(r"\b(week|weekly)\b", message, re.I):
        return 7
    return 1


_FREE_FROM = {a.value: a for a in Allergen}
_WATER = re.compile(r"^(?:plain |drinking |mineral |cold |warm |hot |fresh |some )?water$", re.I)
_CAN_I_EAT = re.compile(r"\s*can\s+i\s+(?:eat|have|take)\b", re.I)
_SKIPPED_MEAL = re.compile(r"\b(?:skipped|missed|haven'?t had)\b", re.I)
_PROTEIN_CHECK = re.compile(
    r"\b(?:enough|too much|too little)\b.*\bprotein\b|\bprotein\b.*\b(?:enough|too much|too little)\b", re.I
)


def _diet_verdict(message: str, food: FoodItem) -> str | None:
    """Direct yes/no for "is X vegan / vegetarian / dairy-free / gluten-free?", computed from catalogue labels."""
    text = message.lower()
    if re.search(r"\bvegan\b", text):
        return f"{food.name}: {'yes, it is vegan.' if food.diet == Diet.VEGAN else 'no, it is not vegan.'}"
    if re.search(r"\bvegetarian\b|\bveg\b", text):
        ok = food.diet in (Diet.VEGAN, Diet.VEGETARIAN)
        return f"{food.name}: {'yes, it is vegetarian.' if ok else 'no, it is not vegetarian.'}"
    for word, allergen in _FREE_FROM.items():
        if re.search(rf"\b{word}[- ]free\b", text):
            ok = allergen not in food.allergens
            return f"{food.name}: {'yes, it has no ' + word if ok else 'no, it contains ' + word}."
    return None


_ORDINALS = {"first": 1, "1st": 1, "one": 1, "second": 2, "2nd": 2, "two": 2, "third": 3, "3rd": 3, "three": 3}
_SKIP = {"skip", "none", "neither", "cancel", "no", "nope", "none of these", "nevermind", "never mind"}


def parse_choice(message: str, options: list[Any]) -> int | None:
    """Return the 0-based chosen option, -1 for "skip", or None if the message isn't an answer."""
    text = message.strip().lower().rstrip(".!")
    if text in _SKIP:
        return -1
    if m := re.fullmatch(r"(?:option\s*|number\s*|#)?(\d)[.)]?", text):
        n = int(m.group(1))
        return n - 1 if 1 <= n <= len(options) else None
    if text in _ORDINALS:
        n = _ORDINALS[text]
        return n - 1 if n <= len(options) else None
    words = set(re.findall(r"[a-z]+", text))
    if words:
        matches = [i for i, f in enumerate(options) if words <= set(re.findall(r"[a-z]+", f.name.lower()))]
        if len(matches) == 1:
            return matches[0]
    return None


class ChatOrchestrator:
    def __init__(
        self,
        *,
        llm: LLMClient,
        catalog: FoodCatalog,
        retriever: HybridRetriever,
        profiles: ProfileService,
        tracking: TrackingService,
        planning: PlanningService,
        checkpointer: BaseCheckpointSaver,
        memory: MemoryService,
    ) -> None:
        self.llm, self.catalog, self.retriever = llm, catalog, retriever
        self.profiles, self.tracking, self.planning = profiles, tracking, planning
        self.memory = memory
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.graph = self._build(checkpointer)

    # ------------------------------------------------------------------ public API
    async def handle(self, user_id: str, message: str) -> ChatResult:
        fresh: ChatState = {
            "user_id": user_id,
            "message": message,
            "effective": "",
            "more": False,
            "analysis": None,
            "notes": [],
            "intent": "",
            "reply": "",
            "data": None,
        }
        async with self._locks[user_id]:  # one in-flight turn per user keeps state consistent
            out = await self.graph.ainvoke(fresh, config={"configurable": {"thread_id": user_id}})
        return ChatResult(out.get("reply", ""), out.get("intent", ""), out.get("data"))

    # ------------------------------------------------------------------ graph wiring
    def _build(self, checkpointer: BaseCheckpointSaver) -> Any:
        g = StateGraph(ChatState)
        for name, fn in {
            "guard": self.n_guard,
            "resolve_choice": self.n_resolve_choice,
            "analyze": self.n_analyze,
            "apply_profile": self.n_apply_profile,
            "profile": self.n_profile,
            "plan": self.n_plan,
            "log": self.n_log,
            "progress": self.n_progress,
            "targets": self.n_targets,
            "food_info": self.n_food_info,
            "suggest": self.n_suggest,
            "undo": self.n_undo,
            "compare": self.n_compare,
            "knowledge": self.n_knowledge,
            "memory": self.n_memory,
            "forget": self.n_forget,
            "out_of_scope": self.n_out_of_scope,
            "help": self.n_help,
            "smalltalk": self.n_smalltalk,
            "finalize": self.n_finalize,
        }.items():
            g.add_node(name, fn)

        g.set_entry_point("guard")
        g.add_conditional_edges(
            "guard",
            lambda s: "finalize" if s.get("reply") else ("resolve_choice" if s.get("pending") else "analyze"),
            {"finalize": "finalize", "resolve_choice": "resolve_choice", "analyze": "analyze"},
        )
        g.add_conditional_edges(
            "resolve_choice",
            lambda s: "finalize" if s.get("reply") else "analyze",
            {"finalize": "finalize", "analyze": "analyze"},
        )
        g.add_edge("analyze", "apply_profile")
        routes = {
            i.value: (
                "profile"
                if i == Intent.PROFILE_UPDATE
                else "plan"
                if i == Intent.MEAL_PLAN
                else "log"
                if i == Intent.LOG_MEAL
                else str(i)
            )
            for i in Intent
        }
        g.add_conditional_edges(
            "apply_profile",
            lambda s: routes[(s.get("analysis") or {}).get("intent", "smalltalk")],
            {v: v for v in set(routes.values())},
        )
        for node in (
            "profile",
            "plan",
            "log",
            "progress",
            "targets",
            "food_info",
            "suggest",
            "undo",
            "compare",
            "knowledge",
            "memory",
            "forget",
            "out_of_scope",
            "help",
            "smalltalk",
        ):
            g.add_edge(node, "finalize")
        g.add_edge("finalize", END)
        return g.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------ nodes
    async def n_guard(self, state: ChatState) -> dict:
        alert = screen_message(state["message"])
        if alert:
            log.warning("safety alert", extra={"kind": alert.kind})
            return {"reply": alert.reply, "intent": f"safety:{alert.kind}", "pending": None}
        return {}

    async def n_resolve_choice(self, state: ChatState) -> dict:
        pending = state["pending"] or {}
        queue = pending.get("queue", [])
        if not queue:
            return {"pending": None}
        current = queue[0]
        options = [f for i in current["option_ids"] if (f := self.catalog.get(i)) is not None]
        choice = parse_choice(state["message"], options)
        if choice is None:  # not an answer: drop the question and treat it as a fresh request
            return {"pending": None}

        resolved = list(pending.get("resolved", []))
        if choice >= 0:
            servings = to_servings(options[choice], current.get("quantity"), current.get("unit"), current["query"])
            resolved.append(
                {
                    "food_id": options[choice].id,
                    "servings": round(servings if current.get("quantity") else current["servings"], 2),
                    "meal_type": current["meal_type"],
                }
            )
        queue = queue[1:]
        if queue:
            nxt = queue[0]
            opts = [self.catalog.get(i) for i in nxt["option_ids"]]
            return {
                "pending": {**pending, "queue": queue, "resolved": resolved},
                "reply": view.options_text(nxt["query"], [o for o in opts if o]),
                "intent": "clarify",
            }
        reply, data = await self._commit_log(
            state["user_id"], resolved, pending.get("not_found", []), pending.get("day_offset", 0)
        )
        return {"pending": None, "reply": reply, "intent": Intent.LOG_MEAL.value, "data": data}

    async def n_analyze(self, state: ChatState) -> dict:
        effective, more = resolve_followup(state["message"], state.get("context"))
        analysis = await self.llm.analyze_turn(effective, state.get("history", []))
        return {"analysis": analysis.model_dump(mode="json"), "effective": effective, "more": more}

    async def n_apply_profile(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        uid = state["user_id"]
        updates = analysis.profile.to_updates()
        notes: list[str] = list(state.get("notes", []))
        if updates:
            _, rejected = await self.profiles.update(uid, updates)
            for field, msg in rejected.items():
                notes.append(f"I ignored {field.replace('_', ' ')}: {msg}.")
        if analysis.intent not in (Intent.FORGET, Intent.MEMORY):
            notes += await self._remember(uid, state["message"], analysis)
        notes += medical_notes(state["message"])
        return {"notes": notes, "intent": analysis.intent.value}

    async def n_profile(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        if not analysis.profile.to_updates():  # a memory-only message: "I don't like paneer", "I'm diabetic"
            notes = state.get("notes", [])
            return {"reply": "\n".join(dict.fromkeys(notes)) if notes else "Got it."}
        profile = await self.profiles.get(state["user_id"])
        parts = ["Got it, I've updated your profile."]
        if profile.is_complete:
            parts.append(view.targets_text(compute_targets(profile)))
            parts.append('Say "make me a meal plan" or tell me what you ate.')
        else:
            parts.append(view.ask_missing(profile.missing_fields))
        return {"reply": self._with_notes("\n".join(parts), state.get("notes", []))}

    async def n_plan(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        uid = state["user_id"]
        profile = await self.profiles.get(uid)
        if conditions := await self.memory.conditions(uid):  # checked first: no point asking for details we won't use
            gate = evaluate_plan_gate(profile, conditions)
            return {"reply": self._with_notes(" ".join(gate.reasons), state.get("notes", []))}
        if not profile.is_complete:
            return {
                "reply": self._with_notes(
                    "I need a few details first. " + view.ask_missing(profile.missing_fields), state.get("notes", [])
                )
            }
        wanted = requested_days(self._msg(state))
        outcome = await self.planning.generate(uid, profile, min(wanted, MAX_PLAN_DAYS), max_kcal=analysis.max_kcal)
        if outcome.plan is None:
            return {"reply": self._with_notes(" ".join(outcome.blocked_reasons), state.get("notes", []))}
        multi = len(outcome.plans) > 1
        text = (
            (view.multi_day_plan_text(outcome.plans) if multi else view.plan_text(outcome.plan)) + "\n\n" + DISCLAIMER
        )
        state_notes = list(state.get("notes", [])) + outcome.notes
        if wanted > MAX_PLAN_DAYS:
            state_notes.append(f"I plan up to {MAX_PLAN_DAYS} days at a time, so here are {MAX_PLAN_DAYS}.")
        return {
            "reply": self._with_notes(text, state_notes),
            "data": {
                "plan": outcome.plan.model_dump(mode="json"),
                "plans": [p.model_dump(mode="json") for p in outcome.plans],
            },
        }

    async def n_log(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        foods_in = [i for i in analysis.meal_items if not _WATER.match(i.name.strip())]
        water = len(foods_in) != len(analysis.meal_items)
        if not foods_in:
            if water:
                profile = await self.profiles.get(state["user_id"])
                return {"reply": knowledge.answer(knowledge.Topic.HYDRATION, profile, None, set())}
            return {"reply": 'What did you eat? For example: "I had 2 rotis and dal for lunch".'}
        items = [MealItemIn(**i.model_dump()) for i in foods_in]
        res = await self.tracking.resolve(items)
        offset = 1 if analysis.period == Period.YESTERDAY else 0

        resolved = [{"food_id": r.food.id, "servings": r.servings, "meal_type": str(r.meal_type)} for r in res.resolved]
        if res.ambiguous:
            queue = [
                {
                    "query": a.query,
                    "option_ids": [o.id for o in a.options],
                    "servings": a.servings,
                    "quantity": a.quantity,
                    "unit": a.unit,
                    "meal_type": str(a.meal_type),
                }
                for a in res.ambiguous
            ]
            first = res.ambiguous[0]
            return {
                "pending": {"queue": queue, "resolved": resolved, "not_found": res.not_found, "day_offset": offset},
                "reply": view.options_text(first.query, first.options),
                "intent": "clarify",
            }
        reply, data = await self._commit_log(state["user_id"], resolved, res.not_found, offset)
        if water:
            reply += "\n\nWater has no calories, so I didn't log it."
        return {"reply": reply, "data": data}

    async def n_progress(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        uid = state["user_id"]
        targets = await self.profiles.targets(uid)
        today = self.tracking.clock().date()
        if analysis.period == Period.WEEK:
            week = [await self.tracking.day_summary(uid, today - timedelta(days=i), targets) for i in range(6, -1, -1)]
            return {"reply": view.week_text(week, targets), "data": {"week": [d.model_dump(mode="json") for d in week]}}
        offset = 1 if analysis.period == Period.YESTERDAY else 0
        day = await self.tracking.day_summary(uid, today - timedelta(days=offset), targets)
        reply = view.progress_text(day, "Yesterday" if offset else "Today")
        if targets and day.entries and _PROTEIN_CHECK.search(self._msg(state)):
            reply += "\n" + view.protein_check_text(day.totals.protein_g, targets.protein_g)
        return {"reply": reply, "data": {"summary": day.model_dump(mode="json")}}

    async def n_targets(self, state: ChatState) -> dict:
        profile = await self.profiles.get(state["user_id"])
        if not profile.is_complete:
            return {"reply": "I can't compute targets yet. " + view.ask_missing(profile.missing_fields)}
        targets = compute_targets(profile)
        notes = list(state.get("notes", []))
        if conditions := await self.memory.conditions(state["user_id"]):
            notes.append(
                f"You've told me about {self._condition_names(conditions)}, so treat these as general numbers and "
                "confirm them with your care team."
            )
        return {
            "reply": self._with_notes(view.targets_text(targets), notes),
            "data": {"targets": targets.model_dump()},
        }

    async def n_food_info(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        msg = self._msg(state)
        query = (analysis.query or "").strip()
        if not query:
            return {"reply": 'Which food? For example: "how many calories are in paneer tikka?"'}
        found = resolve(await self.retriever.search(query, k=4))
        if self._not_found(found):
            return {
                "reply": f"I couldn't find \"{query}\" in my verified food catalogue, so I won't guess its nutrition. "
                'Try a simpler or more common name. (General diet questions like "is keto good?" are outside what '
                "I can answer reliably; a dietitian can help.)"
            }
        if found.status == "ambiguous":
            return {"reply": view.food_options_text(query, [h.food for h in found.hits[:4]])}
        assert found.best is not None  # _not_found() ruled out None
        food = found.best.food
        profile = await self.profiles.get(state["user_id"])
        flags = []
        if clash := sorted(a.value for a in food.allergens & set(profile.allergies)):
            flags.append(f"it contains {', '.join(clash)}, which is on your allergy list.")
        if not food.is_allowed(profile.diet, set(profile.allergies)) and not clash:
            flags.append(f"it isn't {profile.diet.value}.")
        verdict = _diet_verdict(msg, food)
        if verdict is None and _CAN_I_EAT.match(msg):
            fits = food.is_allowed(profile.diet, set(profile.allergies))
            verdict = (
                f"{food.name}: yes, it fits your diet and allergies. No single food is off-limits for a goal; what "
                "matters is the portion and your daily total."
                if fits
                else f"{food.name}: better to avoid, it doesn't fit your diet or allergies."
            )
        extras = []
        if nutrient := knowledge.mentions_unsupported_nutrient(msg):
            extras.append(
                f"I only track calories, protein, carbs and fat, so I can't give the {nutrient} content of this food."
            )
        if profile.is_complete:
            share = food.macros.calories / compute_targets(profile).calories * 100
            extras.append(f"One serving is about {share:.0f}% of your daily calorie target.")
        if conditions := await self.memory.conditions(state["user_id"]):
            extras.append(f"With {self._condition_names(conditions)}, please check portions with your care team.")
        return {
            "reply": (verdict + "\n" if verdict else "")
            + view.food_info_text(food, flags)
            + "".join("\n" + e for e in extras),
            "data": {"food": {"id": food.id, "name": food.name, "macros": food.macros.model_dump()}},
        }

    async def n_suggest(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        uid = state["user_id"]
        profile = await self.profiles.get(uid)
        day = await self.tracking.day_summary(uid, self.tracking.clock().date(), await self.profiles.targets(uid))
        remaining = day.remaining
        if analysis.budget_kcal:  # the user said how many calories they have; never exceed what's actually left
            cap = min(analysis.budget_kcal, remaining.calories) if remaining is not None else analysis.budget_kcal
            remaining = Macros(calories=cap)
        if remaining is not None and remaining.calories <= 0:
            return {
                "reply": "You've reached today's calorie target, so I won't suggest more food. If you're genuinely "
                "hungry, listen to your body; a doctor or dietitian can help if this keeps happening."
            }
        exclude = await self.memory.disliked_food_ids(uid)
        if state.get("more"):
            exclude |= set((state.get("context") or {}).get("shown", []))
        foods = suggest_foods(
            self.catalog,
            profile.diet,
            profile.allergies,
            remaining=remaining,
            meal_type=analysis.meal_type,
            high_protein=analysis.high_protein,
            low_carb=analysis.low_carb,
            exclude=exclude,
        )
        if not foods:
            return {
                "reply": "I'm out of other catalogue foods that fit your diet, allergies, dislikes and "
                "remaining calories."
                if state.get("more")
                else "I couldn't find a catalogue food that fits your diet, allergies and remaining calories."
            }
        prefix = (
            "No problem, an occasional skipped meal is fine. Try not to make up for it by eating much less later.\n"
            if _SKIPPED_MEAL.search(self._msg(state))
            else ""
        )
        text = prefix + view.suggestions_text(
            foods, remaining.calories if remaining else None, analysis.high_protein, analysis.low_carb
        )
        if conditions := await self.memory.conditions(uid):
            text += f"\nBecause of {self._condition_names(conditions)}, please check these with your care team."
        return {"reply": text, "data": {"suggestions": [f.id for f in foods]}}

    async def n_undo(self, state: ChatState) -> dict:
        user_id = state["user_id"]
        day = await self.tracking.day_summary(user_id, self.tracking.clock().date(), None)
        if not day.entries:
            return {"reply": "There's nothing logged today to undo."}
        last = max(day.entries, key=lambda e: e.id)  # only ever the user's own latest entry from today
        await self.tracking.delete(user_id, last.id)
        return {
            "reply": f"Removed {last.servings:g} x {last.food_name} ({last.macros.calories:.0f} kcal) from today's log."
        }

    async def n_compare(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        if not (analysis.query and analysis.query2):
            return {"reply": 'Which two foods? For example: "compare paneer and tofu".'}
        foods: list[FoodItem] = []
        for query in (analysis.query, analysis.query2):
            found = resolve(await self.retriever.search(query, k=4))
            if self._not_found(found):
                return {"reply": f"I couldn't find \"{query}\" in my verified food catalogue, so I can't compare it."}
            if found.status == "ambiguous":
                return {"reply": view.food_options_text(query, [h.food for h in found.hits[:4]])}
            assert found.best is not None  # _not_found() ruled out None
            foods.append(found.best.food)
        if foods[0].id == foods[1].id:
            return {"reply": f"Those both match {foods[0].name}. Try two different foods."}
        reply = view.compare_text(foods[0], foods[1])
        for query, food in zip((analysis.query, analysis.query2), foods, strict=True):
            if query.lower() not in {n.lower() for n in food.names}:  # never silently swap an ingredient for a dish
                reply += f'\nNote: I matched "{query}" to "{food.name}", so this may not be a like-for-like comparison.'
        return {"reply": reply, "data": {"compare": [f.id for f in foods]}}

    async def n_knowledge(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        if analysis.topic is None:
            return {"reply": view.OUT_OF_SCOPE_TEXT}
        uid = state["user_id"]
        profile = await self.profiles.get(uid)
        targets = compute_targets(profile) if profile.is_complete else None
        reply = knowledge.answer(analysis.topic, profile, targets, await self.memory.conditions(uid))
        return {"reply": self._with_notes(reply, state.get("notes", [])), "data": {"topic": analysis.topic.value}}

    async def n_memory(self, state: ChatState) -> dict:
        uid = state["user_id"]
        profile = await self.profiles.get(uid)
        snapshot = await self.memory.snapshot(uid)
        return {"reply": view.memory_text(profile, snapshot), "data": {"memory": snapshot}}

    async def n_forget(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        uid = state["user_id"]
        scope = (analysis.forget or "").strip().lower()
        if not scope:
            return {
                "reply": "What should I forget: your food dislikes, your health conditions, or both? "
                "(Your profile and food log stay as they are.)"
            }
        if scope == "dislikes":
            removed = await self.memory.forget(uid, DISLIKE)
        elif scope == "conditions":
            removed = await self.memory.forget(uid, CONDITION)
        elif scope == "all":
            removed = await self.memory.forget(uid)
        else:
            word = normalize_dislike(scope)
            removed = 0
            for d in await self.memory.dislikes(uid):
                if word and (word in d or d in word):
                    removed += await self.memory.forget(uid, DISLIKE, d)
        if not removed:
            return {"reply": "I didn't have anything like that saved."}
        reply = f"Done, I've forgotten {removed} saved item{'s' if removed != 1 else ''}."
        if scope in ("conditions", "all"):
            reply += (
                " I'll now treat you as having no medical conditions, so if that's not accurate, please check with "
                "your doctor before following any plan."
            )
        return {"reply": reply}

    async def n_out_of_scope(self, state: ChatState) -> dict:
        # The model may call "I have kidney disease" out of scope; we still stored it, so confirm that to the user.
        notes = state.get("notes", [])
        stored = [n for n in notes if n.startswith(("I've noted", "Noted:"))]
        if stored:
            return {"reply": "\n".join(stored)}
        reply = view.OUT_OF_SCOPE_TEXT
        profile = await self.profiles.get(state["user_id"])
        if not profile.is_complete:  # steer the user back to the one thing that unblocks everything else
            reply += "\n\n" + view.ask_missing(profile.missing_fields)
        return {"reply": reply}

    async def n_help(self, state: ChatState) -> dict:  # noqa: ARG002
        return {"reply": view.HELP_TEXT}

    async def n_smalltalk(self, state: ChatState) -> dict:
        profile = await self.profiles.get(state["user_id"])
        text = "Hi! I'm PlanMyMeals, your nutrition assistant. "
        text += (
            view.ask_missing(profile.missing_fields)
            if not profile.is_complete
            else ('Ask for a meal plan, log what you ate, or say "help".')
        )
        return {"reply": text}

    async def n_finalize(self, state: ChatState) -> dict:
        reply = state.get("reply") or 'Sorry, I didn\'t catch that. Say "help" to see what I can do.'
        effective = state.get("effective") or state["message"]
        return {
            "reply": reply,
            "history": [f"user: {state['message']}", f"assistant: {reply[:300]}"],
            "context": next_context(state.get("context"), state.get("intent", ""), effective, state.get("data")),
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _with_notes(text: str, notes: list[str]) -> str:
        return text + ("\n\n" + "\n".join(f"Note: {n}" for n in notes) if notes else "")

    async def _commit_log(
        self, user_id: str, resolved: list[dict], not_found: list[str], day_offset: int = 0
    ) -> tuple[str, dict | None]:
        items = []
        for r in resolved:
            food = self.catalog.get(r["food_id"])
            if food:
                items.append(ResolvedItem(food=food, servings=r["servings"], meal_type=MealType(r["meal_type"])))
        day = self.tracking.clock().date() - timedelta(days=day_offset)
        if items:
            await self.tracking.log(user_id, items, day)
        targets = await self.profiles.targets(user_id)
        summary = await self.tracking.day_summary(user_id, day, targets)
        if not items and not not_found:
            return "Okay, I didn't log anything.", None
        label = "Yesterday" if day_offset else "Today"
        return view.logged_text(items, not_found, summary, label), {"summary": summary.model_dump(mode="json")}

    @staticmethod
    def _msg(state: ChatState) -> str:
        return state.get("effective") or state["message"]

    @staticmethod
    def _not_found(found: Any) -> bool:
        weak = found.status == "ambiguous" and len(found.hits) == 1 and found.hits[0].coverage < 0.99
        return found.status == "not_found" or found.best is None or weak  # a lone partial-word match is no answer

    @staticmethod
    def _condition_names(conditions: set[str]) -> str:
        labels = sorted(CONDITION_LABELS.get(c, c) for c in conditions)
        return ", ".join(labels[:-1]) + (" and " if len(labels) > 1 else "") + labels[-1]

    async def _remember(self, user_id: str, message: str, analysis: TurnAnalysis) -> list[str]:
        """Long-term memory: health conditions (safety-critical) and food dislikes the user just told us."""
        notes: list[str] = []
        conditions = detect_conditions(message)
        if conditions and (new := await self.memory.remember_conditions(user_id, conditions)):
            notes.append(
                f"I've noted {self._condition_names(set(new))}. I won't build calorie plans while that's on file; "
                'say "forget my conditions" to remove it.'
            )
        if analysis.dislikes:
            added = await self.memory.remember_dislikes(user_id, analysis.dislikes)
            if added:
                notes.append(f"Noted: I'll leave out {', '.join(added)} from plans and suggestions.")
            stored = set(await self.memory.dislikes(user_id))
            unknown = [d for d in analysis.dislikes if normalize_dislike(d) not in stored]
            if unknown:
                notes.append(f"I don't have {', '.join(unknown)} in my catalogue, so I can't filter it out yet.")
        return notes
