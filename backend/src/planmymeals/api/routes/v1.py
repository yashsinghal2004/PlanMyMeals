"""Versioned REST API (/api/v1)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import date as date_type
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse

from planmymeals.api.deps import ContainerDep, UserDep
from planmymeals.api.schemas import (
    ChatIn,
    ChatOut,
    Credentials,
    FeedbackIn,
    FoodOut,
    MealEditIn,
    MealLogIn,
    ProfileIn,
    TokenOut,
)
from planmymeals.domain.models import FoodItem, Profile, ResolvedItem, Targets
from planmymeals.domain.nutrition import compute_targets
from planmymeals.models.chat import RenameIn, StreamChatIn
from planmymeals.services.actions import ACTION_ID_PATTERN, ActionBusyError
from planmymeals.services.auth import EmailTakenError, InvalidCredentialsError
from planmymeals.services.chat_turns import ChatBusyError
from planmymeals.services.planning import MAX_PLAN_DAYS
from planmymeals.services.tracking import DaySummary, IdempotencyConflictError, WriteFailedError

router = APIRouter(prefix="/api/v1")
IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key", pattern=ACTION_ID_PATTERN)]


@contextmanager
def _action_errors() -> Iterator[None]:
    try:
        yield
    except IdempotencyConflictError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ChatBusyError as exc:
        raise HTTPException(409, "This chat is still answering. Wait for it to finish, then ask again.") from exc
    except ActionBusyError as exc:
        raise HTTPException(409, "That request is still being processed. Retry in a moment.") from exc
    except WriteFailedError as exc:
        raise HTTPException(503, "Nothing was saved. It is safe to retry.") from exc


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
async def chat(body: ChatIn, user_id: UserDep, c: ContainerDep, idempotency_key: IdempotencyKey = None) -> ChatOut:
    if len(body.message) > c.settings.max_message_chars:
        raise HTTPException(
            413,
            f"Message too long (max {c.settings.max_message_chars} characters)",
        )
    with _action_errors():
        result = await c.turns.handle(user_id, body.message.strip(), action_id=idempotency_key)
    return ChatOut(reply=result.reply, intent=result.intent, data=result.data)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(body: StreamChatIn, user_id: UserDep, c: ContainerDep) -> StreamingResponse:
    """Server-sent events: conversation, token, replace, card, clarify, tool_start, tool_end, done, error.

    `action_id` names this send: repeat it to retry safely (nothing is saved twice)."""
    if len(body.message) > c.settings.max_message_chars:
        raise HTTPException(413, f"Message too long (max {c.settings.max_message_chars} characters)")
    if body.conversation_id and await c.chat_store.info(user_id, body.conversation_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    with _action_errors():
        turn = await c.turns.open(
            user_id,
            body.message.strip(),
            conversation_id=body.conversation_id,
            action_id=body.action_id,
            clarification_id=body.clarification_id,
        )

    async def generate() -> AsyncIterator[str]:
        async for event in turn.events:
            yield _sse(event)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/conversations/{conversation_id}/feedback", status_code=status.HTTP_204_NO_CONTENT, tags=["chat"])
async def give_feedback(conversation_id: str, body: FeedbackIn, user_id: UserDep, c: ContainerDep) -> Response:
    """Optional. Stores only the rating and a reason from a fixed list; deleted with the chat or the account."""
    if not await c.chat_store.add_feedback(user_id, conversation_id, body.rating, body.reason):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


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
    await c.purge_threads(user_id, [conversation_id], whole_user=False)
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
async def log_meal(
    body: MealLogIn, user_id: UserDep, c: ContainerDep, idempotency_key: IdempotencyKey = None
) -> DaySummary:
    """Send `Idempotency-Key` and repeat it on retry: the entry is created once."""
    food = c.catalog.get(body.food_id)
    if food is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown food_id")
    day = body.day or c.tracking.clock().date()
    item = ResolvedItem(food=food, servings=body.servings, meal_type=body.meal_type)

    async def write(saved: list[dict] | None) -> dict:
        if saved is None:
            await c.tracking.log(user_id, [item], day)
        summary = await c.tracking.day_summary(user_id, day, await c.profiles.targets(user_id))
        return summary.model_dump(mode="json")

    with _action_errors():
        action = f"rest:{idempotency_key}" if idempotency_key else None
        result = await c.actions.once(user_id, action, body.model_dump(mode="json"), write)
    return DaySummary.model_validate(result)


@router.patch("/meals/{log_id}", response_model=DaySummary, tags=["meals"])
async def edit_meal(log_id: int, body: MealEditIn, user_id: UserDep, c: ContainerDep) -> DaySummary:
    """Correct an entry. Macros are recomputed from the catalogue."""
    food = None
    if body.food_id and (food := c.catalog.get(body.food_id)) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown food_id")
    with _action_errors():
        entry = await c.tracking.update(user_id, log_id, servings=body.servings, food=food, meal_type=body.meal_type)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Log entry not found")
    day = await c.tracking.entry_day(user_id, log_id)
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
