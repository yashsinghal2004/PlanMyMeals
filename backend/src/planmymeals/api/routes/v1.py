"""Versioned REST API (/api/v1)."""

from __future__ import annotations

from datetime import date as date_type

from fastapi import APIRouter, HTTPException, Query, Response, status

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
from planmymeals.domain.models import Profile, ResolvedItem, Targets
from planmymeals.domain.nutrition import compute_targets
from planmymeals.services.auth import EmailTakenError, InvalidCredentialsError
from planmymeals.services.planning import MAX_PLAN_DAYS
from planmymeals.services.tracking import DaySummary

router = APIRouter(prefix="/api/v1")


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
@router.get("/foods/search", response_model=list[FoodOut], tags=["foods"])
async def search_foods(
    c: ContainerDep, q: str = Query(min_length=1, max_length=100), limit: int = Query(8, ge=1, le=25)
) -> list[FoodOut]:
    hits = await c.retriever.search(q, k=limit)
    return [
        FoodOut(
            id=h.food.id,
            name=h.food.name,
            serving=h.food.serving,
            category=h.food.category,
            diet=h.food.diet,
            allergens=sorted(h.food.allergens),
            macros=h.food.macros,
            match=round(h.fuzzy, 1),
        )
        for h in hits
    ]
