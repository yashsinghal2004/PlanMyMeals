"""Versioned REST API (/api/v1)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import date as date_type

import openai
from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse

from planmymeals.api.deps import ContainerDep, UserDep
from planmymeals.api.schemas import (
    ChatIn,
    ChatOut,
    Credentials,
    FoodOut,
    MealLogIn,
    ProfileIn,
    TokenOut,
)
from planmymeals.container import Container
from planmymeals.domain.models import FoodItem, Profile, ResolvedItem, Targets
from planmymeals.domain.nutrition import compute_targets
from planmymeals.models.chat import RenameIn, StreamChatIn
from planmymeals.services.auth import EmailTakenError, InvalidCredentialsError
from planmymeals.services.planning import MAX_PLAN_DAYS
from planmymeals.services.tracking import DaySummary
from planmymeals.tools import MUTATING

router = APIRouter(prefix="/api/v1")
log = logging.getLogger(__name__)

# One answer at a time per chat: a double click or second tab would interleave and scramble the saved order.
_BUSY: set[str] = set()

# Offline-graph intents -> the agent tool that does the same job (drives dashboard refresh and follow-up links).
_INTENT_TOOL = {
    "profile_update": "update_profile",
    "meal_plan": "make_meal_plan",
    "log_meal": "log_meal",
    "undo": "undo_last_log",
    "progress": "get_progress",
    "targets": "get_targets",
    "forget": "forget",
}


# ---------------------------------------------------------------- auth
@router.post("/auth/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED, tags=["auth"])
async def register(body: Credentials, c: ContainerDep) -> TokenOut:
    try:
        return TokenOut(access_token=await c.auth.register(body.email, body.password))
    except EmailTakenError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from exc


@router.post("/auth/login", response_model=TokenOut, tags=["auth"])
async def login(body: Credentials, c: ContainerDep) -> TokenOut:
    try:
        return TokenOut(access_token=await c.auth.login(body.email, body.password))
    except InvalidCredentialsError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password") from exc


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT, tags=["account"])
async def delete_account(user_id: UserDep, c: ContainerDep) -> Response:
    """Right to erasure: removes the account and every row of the user's data."""
    await c.auth.delete_account(user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------- chat
@router.post("/chat", response_model=ChatOut, tags=["chat"])
async def chat(body: ChatIn, user_id: UserDep, c: ContainerDep) -> ChatOut:
    if len(body.message) > c.settings.max_message_chars:
        raise HTTPException(
            413,
            f"Message too long (max {c.settings.max_message_chars} characters)",
        )
    result = await c.chat.handle(user_id, body.message.strip())
    return ChatOut(reply=result.reply, intent=result.intent, data=result.data)


def _with_cards(m: dict) -> str:
    """Earlier replies as the model should see them: the message plus the details that were shown as cards."""
    cards = (m.get("meta") or {}).get("cards") or []
    if m["role"] != "assistant" or not cards:
        return m["content"]
    return m["content"] + "\n\n[Details shown to the user as cards:\n" + "\n\n".join(cards) + "]"


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


async def _events(c: Container, user_id: str, message: str, history: list[tuple[str, str]]) -> AsyncIterator[dict]:
    """Agent events; the offline (no-model) graph answers in one piece."""
    if hasattr(c.chat, "stream"):
        async for ev in c.chat.stream(user_id, message, history):
            yield ev
        return
    result = await c.chat.handle(user_id, message)
    yield {"type": "token", "content": result.reply}
    tool = _INTENT_TOOL.get(result.intent)  # report the same tool names the agent would, so the UI behaves alike
    yield {"type": "final", "reply": result.reply, "intent": result.intent, "tools": [tool] if tool else []}


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(body: StreamChatIn, user_id: UserDep, c: ContainerDep) -> StreamingResponse:
    """Server-sent events: conversation, token, reset, replace, tool_start, tool_end, done."""
    if len(body.message) > c.settings.max_message_chars:
        raise HTTPException(413, f"Message too long (max {c.settings.max_message_chars} characters)")
    message = body.message.strip()
    conv_id = body.conversation_id
    history: list[tuple[str, str]] = []
    if conv_id:
        saved = await c.chat_store.messages(user_id, conv_id)
        if saved is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
        history = [(m["role"], _with_cards(m)) for m in saved if m["role"] in ("user", "assistant")]
    else:
        conv_id = await c.chat_store.create(user_id, message)
    if conv_id in _BUSY:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "This chat is still answering. Wait for it to finish, then ask again."
        )
    _BUSY.add(conv_id)
    cid: str = conv_id

    async def generate() -> AsyncIterator[str]:
        text, tools, intent, cards, title = "", [], "chat", [], None
        try:
            await c.chat_store.add_message(user_id, cid, "user", message)
            yield _sse({"type": "conversation", "id": cid})
            async for ev in _events(c, user_id, message, history):
                if ev["type"] == "final":
                    text, tools, intent, title = ev["reply"], ev.get("tools", []), ev["intent"], ev.get("title")
                    continue
                if ev["type"] == "card":
                    cards.append(ev["text"])
                if ev["type"] == "token":
                    text += ev["content"]
                elif ev["type"] in ("reset", "replace"):
                    text = ev.get("content", "")
                yield _sse(ev)
            if text.strip():
                await c.chat_store.add_message(
                    user_id, cid, "assistant", text, {"tools": tools, "intent": intent, "cards": cards}
                )
                if title and not history:  # a new chat: name it by what it did, not by "hi"
                    await c.chat_store.rename(user_id, cid, title)
            yield _sse({"type": "done", "intent": intent, "tools": tools, "changed": sorted(set(tools) & MUTATING)})
        except asyncio.CancelledError:  # the client left: keep what was written so far
            if text.strip():
                await c.chat_store.add_message(user_id, cid, "assistant", text, {"partial": True})
            raise
        except openai.RateLimitError:  # the model provider is throttling us: say so instead of a vague error
            log.warning("model provider rate limit reached")
            yield _sse(
                {"type": "error", "message": "The assistant is busy right now. Wait a few seconds and try again."}
            )
        except Exception:
            log.exception("chat stream failed")
            yield _sse({"type": "error", "message": "Something went wrong. Please try again."})
        finally:
            _BUSY.discard(cid)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/conversations", tags=["chat"])
async def list_conversations(user_id: UserDep, c: ContainerDep) -> dict:
    return {"conversations": await c.chat_store.list(user_id)}


@router.get("/conversations/{conversation_id}", tags=["chat"])
async def get_conversation(conversation_id: str, user_id: UserDep, c: ContainerDep) -> dict:
    info = await c.chat_store.info(user_id, conversation_id)
    if info is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return {**info, "messages": await c.chat_store.messages(user_id, conversation_id)}


@router.patch("/conversations/{conversation_id}", tags=["chat"])
async def rename_conversation(conversation_id: str, body: RenameIn, user_id: UserDep, c: ContainerDep) -> dict:
    title = await c.chat_store.rename(user_id, conversation_id, body.title)
    if title is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return {"id": conversation_id, "title": title}


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["chat"])
async def delete_conversation(conversation_id: str, user_id: UserDep, c: ContainerDep) -> Response:
    if not await c.chat_store.delete(user_id, conversation_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------- profile
@router.get("/profile", response_model=Profile, tags=["profile"])
async def get_profile(user_id: UserDep, c: ContainerDep) -> Profile:
    return await c.profiles.get(user_id)


@router.put("/profile", response_model=Profile, tags=["profile"])
async def update_profile(body: ProfileIn, user_id: UserDep, c: ContainerDep) -> Profile:
    profile, rejected = await c.profiles.update(user_id, body.model_dump(exclude_unset=True))
    if rejected:
        raise HTTPException(422, rejected)
    return profile


@router.get("/profile/targets", response_model=Targets, tags=["profile"])
async def get_targets(user_id: UserDep, c: ContainerDep) -> Targets:
    profile = await c.profiles.get(user_id)
    if not profile.is_complete:
        raise HTTPException(status.HTTP_409_CONFLICT, {"missing": profile.missing_fields})
    return compute_targets(profile)


# ---------------------------------------------------------------- meals
@router.get("/meals", response_model=DaySummary, tags=["meals"])
async def day_meals(user_id: UserDep, c: ContainerDep, day: date_type | None = None) -> DaySummary:
    targets = await c.profiles.targets(user_id)
    return await c.tracking.day_summary(user_id, day or c.tracking.clock().date(), targets)


@router.post("/meals", response_model=DaySummary, status_code=status.HTTP_201_CREATED, tags=["meals"])
async def log_meal(body: MealLogIn, user_id: UserDep, c: ContainerDep) -> DaySummary:
    food = c.catalog.get(body.food_id)
    if food is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown food_id")
    day = body.day or c.tracking.clock().date()
    await c.tracking.log(user_id, [ResolvedItem(food=food, servings=body.servings, meal_type=body.meal_type)], day)
    return await c.tracking.day_summary(user_id, day, await c.profiles.targets(user_id))


@router.delete("/meals/{log_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["meals"])
async def delete_meal(log_id: int, user_id: UserDep, c: ContainerDep) -> Response:
    if not await c.tracking.delete(user_id, log_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Log entry not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/history", tags=["meals"])
async def history(user_id: UserDep, c: ContainerDep, days: int = Query(7, ge=1, le=90)) -> dict:
    totals = await c.tracking.history(user_id, days)
    return {"days": [{"date": d.isoformat(), "totals": m.model_dump()} for d, m in totals.items()]}


# ---------------------------------------------------------------- memory
@router.get("/memory", tags=["memory"])
async def get_memory(user_id: UserDep, c: ContainerDep) -> dict:
    """Everything long-term we remember about the user besides the profile (conditions, dislikes)."""
    return await c.memory.snapshot(user_id)


@router.delete("/memory", tags=["memory"])
async def forget_memory(
    user_id: UserDep, c: ContainerDep, kind: str | None = Query(None, pattern="^(condition|dislike)$")
) -> dict:
    """Forget one kind of memory, or all of it when `kind` is omitted."""
    return {"forgotten": await c.memory.forget(user_id, kind)}


# ---------------------------------------------------------------- plans
@router.post("/meal-plan", tags=["plans"])
async def generate_plan(user_id: UserDep, c: ContainerDep, days: int = Query(1, ge=1, le=MAX_PLAN_DAYS)) -> dict:
    profile = await c.profiles.get(user_id)
    if not profile.is_complete:
        raise HTTPException(status.HTTP_409_CONFLICT, {"missing": profile.missing_fields})
    outcome = await c.planning.generate(user_id, profile, days)
    if outcome.plan is None:
        raise HTTPException(422, outcome.blocked_reasons)
    return {
        "plan": outcome.plan.model_dump(mode="json"),  # day 1, for single-day clients
        "plans": [p.model_dump(mode="json") for p in outcome.plans],
        "notes": outcome.notes,
    }


@router.get("/meal-plan/latest", tags=["plans"])
async def latest_plan(user_id: UserDep, c: ContainerDep) -> dict:
    plans = await c.planning.latest_days(user_id)
    if not plans:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No plan generated yet")
    return {"plan": plans[0].model_dump(mode="json"), "plans": [p.model_dump(mode="json") for p in plans]}


# ---------------------------------------------------------------- foods
def _food_out(food: FoodItem, match: float | None = None) -> FoodOut:
    return FoodOut(
        id=food.id,
        name=food.name,
        serving=food.serving,
        category=food.category,
        diet=food.diet,
        allergens=sorted(food.allergens),
        macros=food.macros,
        match=match,
    )


@router.get("/foods/recent", response_model=list[FoodOut], tags=["foods"])
async def recent_foods(user_id: UserDep, c: ContainerDep, limit: int = Query(8, ge=1, le=20)) -> list[FoodOut]:
    """The foods this user logs most often, for one-tap logging."""
    return [_food_out(f) for f in await c.tracking.frequent_foods(user_id, limit)]


@router.get("/foods/search", response_model=list[FoodOut], tags=["foods"])
async def search_foods(
    c: ContainerDep, q: str = Query(min_length=1, max_length=100), limit: int = Query(8, ge=1, le=25)
) -> list[FoodOut]:
    hits = await c.retriever.search(q, k=limit)
    return [_food_out(h.food, round(h.fuzzy, 1)) for h in hits]
