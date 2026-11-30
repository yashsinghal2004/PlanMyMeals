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
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import MealItemIn, MealType, ResolvedItem
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.safety import DISCLAIMER, medical_notes, screen_message
from planmymeals.graph import presenters as view
from planmymeals.llm.base import LLMClient
from planmymeals.llm.schemas import Intent, TurnAnalysis
from planmymeals.services.planning import PlanningService
from planmymeals.services.profile import ProfileService
from planmymeals.services.tracking import TrackingService

log = logging.getLogger(__name__)
HISTORY_LIMIT = 20


def _append_trim(left: list[str] | None, right: list[str] | None) -> list[str]:
    return ((left or []) + (right or []))[-HISTORY_LIMIT:]


class ChatState(TypedDict, total=False):
    user_id: str
    message: str
    history: Annotated[list[str], _append_trim]  # persists across turns
    pending: dict | None  # persists: an unanswered clarification question
    # --- per-turn fields (reset by the caller on every invocation) ---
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
        profiles: ProfileService,
        tracking: TrackingService,
        planning: PlanningService,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self.llm, self.catalog = llm, catalog
        self.profiles, self.tracking, self.planning = profiles, tracking, planning
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.graph = self._build(checkpointer)

    # ------------------------------------------------------------------ public API
    async def handle(self, user_id: str, message: str) -> ChatResult:
        fresh: ChatState = {
            "user_id": user_id,
            "message": message,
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
        for node in ("profile", "plan", "log", "progress", "help", "smalltalk"):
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
            resolved.append(
                {"food_id": options[choice].id, "servings": current["servings"], "meal_type": current["meal_type"]}
            )
        queue = queue[1:]
        if queue:
            nxt = queue[0]
            opts = [self.catalog.get(i) for i in nxt["option_ids"]]
            return {
                "pending": {"queue": queue, "resolved": resolved, "not_found": pending.get("not_found", [])},
                "reply": view.options_text(nxt["query"], [o for o in opts if o]),
                "intent": "clarify",
            }
        reply, data = await self._commit_log(state["user_id"], resolved, pending.get("not_found", []))
        return {"pending": None, "reply": reply, "intent": Intent.LOG_MEAL.value, "data": data}

    async def n_analyze(self, state: ChatState) -> dict:
        analysis = await self.llm.analyze_turn(state["message"], state.get("history", []))
        return {"analysis": analysis.model_dump(mode="json")}

    async def n_apply_profile(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        updates = analysis.profile.to_updates()
        notes: list[str] = list(state.get("notes", []))
        if updates:
            _, rejected = await self.profiles.update(state["user_id"], updates)
            for field, msg in rejected.items():
                notes.append(f"I ignored {field.replace('_', ' ')}: {msg}.")
        notes += medical_notes(state["message"])
        return {"notes": notes, "intent": analysis.intent.value}

    async def n_profile(self, state: ChatState) -> dict:
        profile = await self.profiles.get(state["user_id"])
        parts = ["Got it, I've updated your profile."]
        if profile.is_complete:
            parts.append(view.targets_text(compute_targets(profile)))
            parts.append('Say "make me a meal plan" or tell me what you ate.')
        else:
            parts.append(view.ask_missing(profile.missing_fields))
        return {"reply": self._with_notes("\n".join(parts), state.get("notes", []))}

    async def n_plan(self, state: ChatState) -> dict:
        profile = await self.profiles.get(state["user_id"])
        if not profile.is_complete:
            return {
                "reply": self._with_notes(
                    "I need a few details first. " + view.ask_missing(profile.missing_fields), state.get("notes", [])
                )
            }
        outcome = await self.planning.generate(state["user_id"], profile)
        if outcome.plan is None:
            return {"reply": self._with_notes(" ".join(outcome.blocked_reasons), state.get("notes", []))}
        text = view.plan_text(outcome.plan) + "\n\n" + DISCLAIMER
        state_notes = list(state.get("notes", [])) + outcome.notes
        return {
            "reply": self._with_notes(text, state_notes),
            "data": {"plan": outcome.plan.model_dump(mode="json")},
        }

    async def n_log(self, state: ChatState) -> dict:
        analysis = TurnAnalysis.model_validate(state["analysis"])
        if not analysis.meal_items:
            return {"reply": 'What did you eat? For example: "I had 2 rotis and dal for lunch".'}
        items = [MealItemIn(**i.model_dump()) for i in analysis.meal_items]
        res = await self.tracking.resolve(items)

        resolved = [{"food_id": r.food.id, "servings": r.servings, "meal_type": str(r.meal_type)} for r in res.resolved]
        if res.ambiguous:
            queue = [
                {
                    "query": a.query,
                    "option_ids": [o.id for o in a.options],
                    "servings": a.servings,
                    "meal_type": str(a.meal_type),
                }
                for a in res.ambiguous
            ]
            first = res.ambiguous[0]
            return {
                "pending": {"queue": queue, "resolved": resolved, "not_found": res.not_found},
                "reply": view.options_text(first.query, first.options),
                "intent": "clarify",
            }
        reply, data = await self._commit_log(state["user_id"], resolved, res.not_found)
        return {"reply": reply, "data": data}

    async def n_progress(self, state: ChatState) -> dict:
        targets = await self.profiles.targets(state["user_id"])
        day = await self.tracking.day_summary(state["user_id"], self.tracking.clock().date(), targets)
        return {"reply": view.progress_text(day), "data": {"summary": day.model_dump(mode="json")}}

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
        return {
            "reply": reply,
            "history": [f"user: {state['message']}", f"assistant: {reply[:300]}"],
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _with_notes(text: str, notes: list[str]) -> str:
        return text + ("\n\n" + "\n".join(f"Note: {n}" for n in notes) if notes else "")

    async def _commit_log(self, user_id: str, resolved: list[dict], not_found: list[str]) -> tuple[str, dict | None]:
        items = []
        for r in resolved:
            food = self.catalog.get(r["food_id"])
            if food:
                items.append(ResolvedItem(food=food, servings=r["servings"], meal_type=MealType(r["meal_type"])))
        if items:
            await self.tracking.log(user_id, items)
        targets = await self.profiles.targets(user_id)
        day = await self.tracking.day_summary(user_id, self.tracking.clock().date(), targets)
        if not items and not not_found:
            return "Okay, I didn't log anything.", None
        return view.logged_text(items, not_found, day), {"summary": day.model_dump(mode="json")}
