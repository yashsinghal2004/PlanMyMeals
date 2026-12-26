"""One chat turn, whatever the client: the single place that decides who answers and what the user is told.

Order: replay a repeated action -> apply the answer to an open clarification in code -> run the assistant (agent or
offline graph) -> if the model fails, use the offline graph only when nothing was saved yet -> report honestly.

The turn runs in its own task: a client that disconnects does not abort a half-done write, and retrying with the same
action id returns what actually happened."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import openai

from planmymeals.agents import presenters as view
from planmymeals.agents.choices import parse_choice
from planmymeals.agents.meal_agent import MealAgent
from planmymeals.agents.offline_graph import ChatOrchestrator, ChatResult
from planmymeals.core.metrics import Metrics
from planmymeals.core.scope import ACTIVE_ACTION, ActionScope
from planmymeals.core.telemetry import Telemetry
from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import MealType, ResolvedItem
from planmymeals.domain.safety import screen_message
from planmymeals.services.actions import ActionStore, Claim
from planmymeals.services.chat_store import ChatStore
from planmymeals.services.profile import ProfileService
from planmymeals.services.tracking import (
    MAX_SERVINGS,
    MIN_SERVINGS,
    IdempotencyConflictError,
    TrackingService,
    WriteFailedError,
    to_servings,
)
from planmymeals.tools import MUTATING

log = logging.getLogger(__name__)

Emit = Callable[[dict], Awaitable[None]]

FALLBACK_NOTE = "The AI model is unavailable, so the basic offline assistant handled this message."
STALE_QUESTION = "That question was already answered or replaced, so I changed nothing. Check Today's log."
NOTHING_SAVED = "Something went wrong and nothing was saved. You can safely retry."
_BARE_CANCEL = {"cancel", "skip", "never mind", "nevermind"}
NOTHING_TO_CANCEL = 'There is nothing waiting to cancel, so I changed nothing. Say "undo" to remove the last entry.'
# "I had 2 rotis but don't log it": the two halves conflict, and only not writing can be taken back.
_DO_NOT_LOG = re.compile(
    r"\b(?:(?:do not|don['’]?t|dont|please not)\s+(?:log|record|save|add|track)"
    r"|without\s+(?:logging|recording|saving))\b",
    re.IGNORECASE,
)
ASKED_NOT_TO_LOG = (
    "You asked me not to log that, so I saved nothing from this message. "
    'To record a meal, send it without that instruction. To remove an earlier entry, say "undo that".'
)
BUSY_PROVIDER = "The assistant is busy right now. Nothing was saved. Wait a few seconds and retry."

# Offline-graph intents -> the agent tool that does the same job (drives dashboard refresh and follow-up links).
_INTENT_TOOL = {
    "profile_update": "update_profile",
    "meal_plan": "make_meal_plan",
    "log_meal": "log_meal",
    "undo": "undo_last_log",
    "correction": "correct_log",
    "progress": "get_progress",
    "targets": "get_targets",
    "forget": "forget",
}


def saved_lines(receipts: Sequence[dict]) -> list[str]:
    verbs = {"log": "saved", "remove": "removed", "update": "corrected to"}
    return [f"{verbs.get(r['kind'], r['kind'])} {item}" for r in receipts for item in r.get("items", [])]


def saved_report(receipts: Sequence[dict]) -> str:
    return (
        "This was already done, even though the answer didn't finish:\n"
        + "\n".join(f"  - {line}" for line in saved_lines(receipts))
        + "\nYou don't need to send it again. Check Today's log to review or correct it."
    )


@dataclass
class Turn:
    conversation_id: str | None
    events: AsyncIterator[dict]


class ChatTurnService:
    def __init__(
        self,
        *,
        bot: ChatOrchestrator | MealAgent,
        offline: ChatOrchestrator,
        actions: ActionStore,
        chat_store: ChatStore,
        tracking: TrackingService,
        profiles: ProfileService,
        catalog: FoodCatalog,
        metrics: Metrics,
        telemetry: Telemetry,
        on_intent: Callable[[str], None],
        timeout_s: float = 90.0,
    ) -> None:
        self.bot, self.offline, self.actions, self.chat_store = bot, offline, actions, chat_store
        self.tracking, self.profiles, self.catalog = tracking, profiles, catalog
        self.metrics, self.telemetry, self.on_intent, self.timeout_s = metrics, telemetry, on_intent, timeout_s
        self.provider = f"agent:{bot.name}" if isinstance(bot, MealAgent) else "offline"
        self._busy: set[str] = set()  # one answer at a time per chat, or the saved order is scrambled
        self._tasks: set[asyncio.Task] = set()

    async def drain(self) -> None:
        """Let running turns finish on shutdown."""
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=10)

    # ------------------------------------------------------------------ entry points
    async def open(
        self,
        user_id: str,
        message: str,
        *,
        conversation_id: str | None = None,
        action_id: str | None = None,
        clarification_id: str | None = None,
    ) -> Turn:
        """A saved, streamed web turn. Raises before streaming on a missing chat, a busy chat or a key conflict.
        The caller has already checked that `conversation_id`, if given, belongs to the user."""
        action_id = f"chat:{action_id or uuid.uuid4().hex}"
        if conversation_id and conversation_id in self._busy:
            raise ChatBusyError
        claim = await self.actions.claim(user_id, action_id, [message, clarification_id], conversation_id)
        if claim.state != "new":
            self.metrics.replays.labels(claim.state).inc()
        cid = claim.conversation_id or conversation_id
        if claim.state == "replay":
            return Turn(cid, _replay(claim.outcome or {}))
        if cid is None:
            cid = await self.chat_store.create(user_id, message)
        if cid in self._busy:
            raise ChatBusyError
        self._busy.add(cid)
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        task = asyncio.create_task(self._saved_turn(queue, user_id, message, cid, action_id, clarification_id, claim))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        async def events() -> AsyncIterator[dict]:
            while (event := await queue.get()) is not None:
                yield event

        return Turn(cid, events())

    async def handle(
        self, user_id: str, message: str, history: Sequence[tuple[str, str]] = (), *, action_id: str | None = None
    ) -> ChatResult:
        """One-shot answer for the JSON endpoint and MCP (not saved as a conversation)."""
        action_id = f"api:{action_id or uuid.uuid4().hex}"
        claim = await self.actions.claim(user_id, action_id, [message])
        if claim.state == "replay" and claim.outcome is not None:
            r = claim.outcome["result"]
            return ChatResult(r["reply"], r["intent"], r["data"])
        if claim.state == "reconcile":
            result = ChatResult(saved_report(claim.receipts or []), "log_meal", None)
            await self.actions.finish(user_id, action_id, {"result": vars(result)})
            return result
        events: list[dict] = []

        async def collect(event: dict) -> None:
            events.append(event)

        try:
            summary = await self._run(user_id, message, history, "", action_id, None, collect)
        except BaseException:
            await self.actions.finish(user_id, action_id, None)
            raise
        if summary["failed"]:
            await self.actions.finish(user_id, action_id, None)
            return ChatResult(summary["reply"], "error", None)
        cards = [e["text"] for e in events if e["type"] == "card"]
        result = ChatResult("\n\n".join([summary["reply"], *cards]), summary["intent"], summary["data"])
        await self.actions.finish(user_id, action_id, {"result": vars(result)})
        return result

    async def pending_question(self, user_id: str, conversation_id: str) -> dict | None:
        """The chat's unanswered "which one?", so a reloaded page can offer the same choices."""
        question = await self.tracking.open_question(user_id, conversation_id)
        return self._clarify_event(question) if question else None

    # ------------------------------------------------------------------ one persisted turn
    async def _saved_turn(
        self,
        queue: asyncio.Queue,
        user_id: str,
        message: str,
        cid: str,
        action_id: str,
        clarification_id: str | None,
        claim: Claim,
    ) -> None:
        outcome: dict | None = None
        shown: list[dict] = [{"type": "conversation", "id": cid}]

        async def emit(event: dict) -> None:
            if event["type"] not in ("tool_start", "tool_end"):
                shown.append(event)
            await queue.put(event)

        try:
            saved = await self.chat_store.messages(user_id, cid) or []
            history = [(m["role"], _with_cards(m)) for m in saved if m["role"] in ("user", "assistant")]
            if claim.state != "new" and history and history[-1] == ("user", message):
                history.pop()  # the earlier attempt already saved this message
            else:
                await self.chat_store.add_message(user_id, cid, "user", message)
            await queue.put(shown[0])
            if claim.state == "reconcile":
                text = saved_report(claim.receipts or [])
                await emit({"type": "replace", "content": text})
                summary = self._summary(text, "log_meal", ["log_meal"], "code", claim.receipts or [])
            else:
                summary = await self._run(user_id, message, history, cid, action_id, clarification_id, emit)
            if summary["failed"]:
                await emit(
                    {"type": "error", "message": summary["reply"], "retryable": True, "provider": summary["provider"]}
                )
                return
            cards = [e["text"] for e in shown if e["type"] == "card"]
            meta = {
                "tools": summary["tools"],
                "intent": summary["intent"],
                "cards": cards,
                "provider": summary["provider"],
            }
            await self.chat_store.add_message(user_id, cid, "assistant", summary["reply"], meta)
            if summary["title"] and not history:  # a new chat: name it by what it did, not by "hi"
                await self.chat_store.rename(user_id, cid, summary["title"])
            self.on_intent(summary["intent"])
            done = {
                "type": "done",
                "intent": summary["intent"],
                "tools": summary["tools"],
                "changed": sorted(set(summary["tools"]) & MUTATING),
                "provider": summary["provider"],
                "saved": summary["saved"],
            }
            await emit(done)
            outcome = {"events": shown}
        except Exception as exc:  # noqa: BLE001
            _log_failure(exc)
            scope_saved = await self._receipt_lines(user_id, action_id)
            text = NOTHING_SAVED if not scope_saved else saved_report(scope_saved)
            await queue.put({"type": "error", "message": text, "retryable": True})
        finally:
            try:
                await self.actions.finish(user_id, action_id, outcome, cid)
            finally:
                self._busy.discard(cid)
                await queue.put(None)

    async def _receipt_lines(self, user_id: str, action_id: str) -> list[dict]:
        from sqlalchemy import select

        from planmymeals.db.models import WriteReceiptRow

        async with self.actions.sm() as s:
            rows = await s.execute(
                select(WriteReceiptRow).where(
                    WriteReceiptRow.user_id == user_id, WriteReceiptRow.action_id == action_id
                )
            )
            return [{"kind": r.kind, **r.result} for r in rows.scalars()]

    # ------------------------------------------------------------------ who answers
    async def _run(
        self,
        user_id: str,
        message: str,
        history: Sequence[tuple[str, str]],
        cid: str,
        action_id: str,
        clarification_id: str | None,
        emit: Emit,
    ) -> dict[str, Any]:
        scope = ActionScope(user_id, action_id, cid)
        token = ACTIVE_ACTION.set(scope)
        started = time.perf_counter()
        provider, outcome = self.provider, "ok"
        try:
            with self.telemetry.tracer.start_as_current_span("pmm.turn") as span:
                summary = await self._answer_question(user_id, message, cid, clarification_id, emit)
                if summary is None:
                    summary = await self._assistant(user_id, message, history, cid, scope, emit)
                provider = summary["provider"]
                outcome = "error" if summary["failed"] else "partial" if summary["partial"] else "ok"
                span.set_attribute("pmm.provider", provider)
                span.set_attribute("pmm.outcome", outcome)
                span.set_attribute("pmm.writes", len(scope.writes))
                span.set_attribute("pmm.duplicates_prevented", scope.duplicates_prevented)
                question = await self.tracking.open_question(user_id, cid)
                if question and question.action_id == action_id:
                    await emit(self._clarify_event(question))
                elif question and clarification_id is None and summary["provider"] != "code":
                    # the user moved on: close it so a later "1" cannot save something they no longer mean
                    await self.tracking.close_questions(user_id, cid)
                return summary
        finally:
            ACTIVE_ACTION.reset(token)
            self.metrics.turns.labels(provider.split(":")[0], outcome).inc()
            self.metrics.turn_latency.labels(provider.split(":")[0]).observe(time.perf_counter() - started)

    @staticmethod
    def _summary(
        reply: str,
        intent: str,
        tools: list[str],
        provider: str,
        receipts: Sequence[dict] = (),
        *,
        data: dict | None = None,
        title: str | None = None,
        failed: bool = False,
        partial: bool = False,
    ) -> dict[str, Any]:
        return {
            "reply": reply,
            "intent": intent,
            "tools": tools,
            "provider": provider,
            "saved": saved_lines(receipts),
            "data": data,
            "title": title,
            "failed": failed,
            "partial": partial,
        }

    async def _assistant(
        self,
        user_id: str,
        message: str,
        history: Sequence[tuple[str, str]],
        cid: str,
        scope: ActionScope,
        emit: Emit,
    ) -> dict[str, Any]:
        if not isinstance(self.bot, MealAgent):
            return await self._offline(user_id, message, cid, scope, emit, "offline")
        tools: list[str] = []
        final: dict = {}

        async def consume(agent: MealAgent) -> None:
            async for event in agent.stream(user_id, message, history):
                if event["type"] == "final":
                    final.update(event)
                    continue
                if event["type"] == "tool_start":
                    tools.append(event["tool"])
                await emit(event)

        try:
            await asyncio.wait_for(consume(self.bot), self.timeout_s)
        except Exception as exc:  # noqa: BLE001 - any model/provider failure
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError, openai.APITimeoutError)):
                self.metrics.timeouts.labels("turn").inc()
            _log_failure(exc)
            if scope.writes or scope.profile_changed:  # never run it again: say what is already saved
                text = (
                    saved_report(scope.writes) if scope.writes else "Your change was saved, then the assistant failed."
                )
                await emit({"type": "replace", "content": text})
                return self._summary(
                    text,
                    tools[-1] if tools else "chat",
                    tools,
                    self.provider,
                    scope.writes,
                    partial=True,
                )
            self.metrics.llm_fallbacks.labels("agent_turn", type(exc).__name__).inc()
            try:
                return await self._offline(user_id, message, cid, scope, emit, "offline-fallback")
            except Exception as again:  # noqa: BLE001
                _log_failure(again)
                busy = isinstance(exc, openai.RateLimitError)
                return self._summary(
                    BUSY_PROVIDER if busy else NOTHING_SAVED, "error", tools, "offline-fallback", failed=True
                )
        return self._summary(
            final["reply"],
            final["intent"],
            final.get("tools", []),
            self.provider if not final["intent"].startswith("safety:") else "code",
            scope.writes,
            title=final.get("title"),
        )

    async def _offline(
        self, user_id: str, message: str, cid: str, scope: ActionScope, emit: Emit, provider: str
    ) -> dict[str, Any]:
        thread = f"{user_id}:{cid}" if cid else user_id
        try:
            result = await self.offline.handle(user_id, message, thread_id=thread)
        except WriteFailedError:
            return self._summary(NOTHING_SAVED, "error", [], provider, failed=True)
        reply = result.reply
        if provider == "offline-fallback":
            reply = f"{FALLBACK_NOTE}\n\n{reply}"
        await emit({"type": "token", "content": reply})
        tool = _INTENT_TOOL.get(result.intent)  # report the same tool names the agent would, so the UI behaves alike
        if tool is None and scope.writes:
            tool = "log_meal"
        return self._summary(reply, result.intent, [tool] if tool else [], provider, scope.writes, data=result.data)

    # ------------------------------------------------------------------ clarification answers
    async def _answer_question(
        self, user_id: str, message: str, cid: str, clarification_id: str | None, emit: Emit
    ) -> dict[str, Any] | None:
        """Apply "2" / "the curry" / "skip" to the open question, in code. None -> not an answer."""
        if screen_message(message):
            await self.tracking.close_questions(user_id, cid)
            return None
        question = await self.tracking.open_question(user_id, cid)
        if clarification_id and (question is None or question.id != clarification_id):
            return await self._say(STALE_QUESTION, "clarify", emit)
        if _DO_NOT_LOG.search(message):  # decided here, so neither a model nor the offline parser can write
            if question is not None:
                await self.tracking.close_questions(user_id, cid)
            return await self._say(ASKED_NOT_TO_LOG, "clarify", emit)
        if question is None:
            # A second "cancel" has nothing to cancel. A real model read it as "undo" and deleted a saved entry.
            if message.strip().lower().rstrip(".!") in _BARE_CANCEL:
                return await self._say(NOTHING_TO_CANCEL, "clarify", emit)
            return None
        item = question.queue[question.position]
        options = [f for i in item["option_ids"] if (f := self.catalog.get(i)) is not None]
        choice = parse_choice(message, options)
        if choice is None:
            return None
        day = question.log_date
        added: list[ResolvedItem] = []
        text = f"Okay, I didn't add {item['query']}."
        if choice >= 0:
            food = options[choice]
            servings = (
                to_servings(food, item["quantity"], item["unit"], item["query"])
                if item["quantity"]
                else item["servings"]
            )
            if MIN_SERVINGS <= servings <= MAX_SERVINGS:
                added = [ResolvedItem(food=food, servings=round(servings, 2), meal_type=MealType(item["meal_type"]))]
                try:
                    await self.tracking.log(user_id, added, day, key=f"clar:{question.id}:{question.position}")
                except IdempotencyConflictError:
                    return await self._say(STALE_QUESTION, "clarify", emit)
                except WriteFailedError:
                    return self._summary(NOTHING_SAVED, "error", [], "code", failed=True)
            else:
                text = f"I didn't save {item['query']}: that quantity is out of range. Tell me the amount again."
        await self.tracking.advance_question(question.id, question.position)
        remaining = await self.tracking.open_question(user_id, cid)
        scope = ACTIVE_ACTION.get()
        assert scope is not None
        earlier = await self._receipt_lines(user_id, question.action_id) if question.action_id else []
        if added:
            summary = await self.tracking.day_summary(user_id, day, await self.profiles.targets(user_id))
            today = self.tracking.clock().date()
            label = "Today" if day == today else "Yesterday" if (today - day).days == 1 else day.isoformat()
            text = view.logged_text(added, [], summary, label)
        elif choice == -1 and not earlier:
            text = "Okay, I didn't log anything."
        elif earlier:
            kept = ", ".join(line for r in earlier for line in r.get("items", []))
            text += f" Already saved from that message and unchanged: {kept}."
        if remaining is not None:
            next_ = remaining.queue[remaining.position]
            opts = [f for i in next_["option_ids"] if (f := self.catalog.get(i)) is not None]
            text += "\n\n" + view.options_text(next_["query"], opts)
        await emit({"type": "token", "content": text})
        if remaining is not None:
            await emit(self._clarify_event(remaining))
        tools = ["log_meal"] if added else []
        return self._summary(text, "clarify" if remaining is not None else "log_meal", tools, "code", scope.writes)

    async def _say(self, text: str, intent: str, emit: Emit) -> dict[str, Any]:
        await emit({"type": "token", "content": text})
        return self._summary(text, intent, [], "code")

    def _clarify_event(self, question: Any) -> dict:
        item = question.queue[question.position]
        options = [f for i in item["option_ids"] if (f := self.catalog.get(i)) is not None]
        return {
            "type": "clarify",
            "id": question.id,
            "query": item["query"],
            "options": [
                {"value": str(n), "label": f"{f.name} ({f.serving}, {f.macros.calories:.0f} kcal)"}
                for n, f in enumerate(options, start=1)
            ],
        }


class ChatBusyError(Exception):
    """This chat is still answering the previous message."""


async def _replay(outcome: dict) -> AsyncIterator[dict]:
    for event in outcome.get("events", []):
        yield {**event, "replayed": True}


def _with_cards(m: dict) -> str:
    """Earlier replies as the model should see them: the message plus the details that were shown as cards."""
    cards = (m.get("meta") or {}).get("cards") or []
    if m["role"] != "assistant" or not cards:
        return m["content"]
    return m["content"] + "\n\n[Details shown to the user as cards:\n" + "\n\n".join(cards) + "]"


def _log_failure(exc: BaseException) -> None:
    """Type and location only: exception messages can echo what the user typed."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f"{frames[-1].filename.rsplit('planmymeals', 1)[-1]}:{frames[-1].lineno}" if frames else "?"
    log.error("chat turn failed", extra={"error": type(exc).__name__, "where": where})
