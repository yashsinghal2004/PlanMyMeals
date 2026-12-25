"""Data access. Every query that touches user data is scoped by `user_id`."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from planmymeals.db.models import (
    ActionRow,
    ApiTokenRow,
    ChatMessageRow,
    ClarificationRow,
    ConversationRow,
    FeedbackRow,
    MealLogRow,
    MealPlanRow,
    ProfileRow,
    UserFactRow,
    UserRow,
    WriteReceiptRow,
)
from planmymeals.domain.models import Macros, Profile


class UserRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def create(self, email: str, password_hash: str) -> UserRow:
        user = UserRow(email=email.lower(), password_hash=password_hash)
        self.s.add(user)
        await self.s.flush()
        return user

    async def by_email(self, email: str) -> UserRow | None:
        return (await self.s.execute(select(UserRow).where(UserRow.email == email.lower()))).scalar_one_or_none()

    async def get(self, user_id: str) -> UserRow | None:
        return await self.s.get(UserRow, user_id)

    async def delete_everything(self, user_id: str) -> None:
        for model in (
            ChatMessageRow,
            ConversationRow,
            MealLogRow,
            MealPlanRow,
            ProfileRow,
            ApiTokenRow,
            UserFactRow,
            ActionRow,
            WriteReceiptRow,
            ClarificationRow,
            FeedbackRow,
        ):
            await self.s.execute(delete(model).where(model.user_id == user_id))
        await self.s.execute(delete(UserRow).where(UserRow.id == user_id))


class ProfileRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def get(self, user_id: str) -> Profile:
        row = await self.s.get(ProfileRow, user_id)
        if row is None:
            return Profile()
        return Profile.model_validate(
            {
                "age": row.age,
                "sex": row.sex,
                "weight_kg": row.weight_kg,
                "height_cm": row.height_cm,
                "activity_level": row.activity_level,
                "goal_type": row.goal_type,
                "goal_weight_kg": row.goal_weight_kg,
                "diet": row.diet,
                "allergies": row.allergies or [],
            }
        )

    async def save(self, user_id: str, profile: Profile) -> None:
        row = await self.s.get(ProfileRow, user_id) or ProfileRow(user_id=user_id)
        data = profile.model_dump(mode="json")
        for key, value in data.items():
            setattr(row, key, value)
        self.s.add(row)
        await self.s.flush()


class MealLogRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def add_many(self, rows: Sequence[MealLogRow]) -> None:
        self.s.add_all(rows)
        await self.s.flush()

    async def for_day(self, user_id: str, day: date) -> list[MealLogRow]:
        stmt = (
            select(MealLogRow).where(MealLogRow.user_id == user_id, MealLogRow.log_date == day).order_by(MealLogRow.id)
        )
        return list((await self.s.execute(stmt)).scalars())

    async def get(self, user_id: str, log_id: int) -> MealLogRow | None:
        row = await self.s.get(MealLogRow, log_id)
        return row if row is not None and row.user_id == user_id else None

    async def delete(self, user_id: str, log_id: int) -> bool:
        res = await self.s.execute(delete(MealLogRow).where(MealLogRow.user_id == user_id, MealLogRow.id == log_id))
        return bool(getattr(res, "rowcount", 0))

    async def frequent_food_ids(self, user_id: str, since: date, limit: int) -> list[str]:
        """Foods this user logs most (ties: most recent first), from `since` on."""
        stmt = (
            select(MealLogRow.food_id)
            .where(MealLogRow.user_id == user_id, MealLogRow.log_date >= since)
            .group_by(MealLogRow.food_id)
            .order_by(func.count().desc(), func.max(MealLogRow.id).desc())
            .limit(limit)
        )
        return list((await self.s.execute(stmt)).scalars())

    async def daily_totals(self, user_id: str, start: date, end: date) -> dict[date, Macros]:
        stmt = (
            select(
                MealLogRow.log_date,
                func.sum(MealLogRow.calories),
                func.sum(MealLogRow.protein_g),
                func.sum(MealLogRow.carbs_g),
                func.sum(MealLogRow.fat_g),
            )
            .where(MealLogRow.user_id == user_id, MealLogRow.log_date.between(start, end))
            .group_by(MealLogRow.log_date)
            .order_by(MealLogRow.log_date)
        )
        return {
            d: Macros(calories=c or 0, protein_g=p or 0, carbs_g=cb or 0, fat_g=f or 0)
            for d, c, p, cb, f in (await self.s.execute(stmt)).all()
        }


class PlanRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def save(self, user_id: str, payload: dict) -> None:
        self.s.add(MealPlanRow(user_id=user_id, payload=payload))
        await self.s.flush()

    async def latest(self, user_id: str) -> dict | None:
        stmt = (
            select(MealPlanRow.payload).where(MealPlanRow.user_id == user_id).order_by(MealPlanRow.id.desc()).limit(1)
        )
        return (await self.s.execute(stmt)).scalar_one_or_none()


class ApiTokenRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def add(self, row: ApiTokenRow) -> None:
        self.s.add(row)
        await self.s.flush()

    async def by_hash(self, token_hash: str) -> ApiTokenRow | None:
        stmt = select(ApiTokenRow).where(ApiTokenRow.token_hash == token_hash)
        return (await self.s.execute(stmt)).scalar_one_or_none()

    async def for_user(self, user_id: str) -> list[ApiTokenRow]:
        stmt = select(ApiTokenRow).where(ApiTokenRow.user_id == user_id).order_by(ApiTokenRow.created_at)
        return list((await self.s.execute(stmt)).scalars())

    async def revoke(self, user_id: str, token_id: str, when: datetime) -> bool:
        row = await self.s.get(ApiTokenRow, token_id)
        if row is None or row.user_id != user_id:  # never reveal or touch another user's token
            return False
        row.revoked_at = row.revoked_at or when
        return True


class FactRepo:
    """Per-user long-term memory (conditions, dislikes). Always scoped by user_id."""

    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    async def add(self, user_id: str, kind: str, value: str) -> bool:
        stmt = select(UserFactRow).where(
            UserFactRow.user_id == user_id, UserFactRow.kind == kind, UserFactRow.value == value
        )
        if (await self.s.execute(stmt)).scalar_one_or_none() is not None:
            return False
        self.s.add(UserFactRow(user_id=user_id, kind=kind, value=value))
        await self.s.flush()
        return True

    async def list(self, user_id: str, kind: str | None = None) -> list[UserFactRow]:
        stmt = select(UserFactRow).where(UserFactRow.user_id == user_id).order_by(UserFactRow.id)
        if kind:
            stmt = stmt.where(UserFactRow.kind == kind)
        return list((await self.s.execute(stmt)).scalars())

    async def remove(self, user_id: str, kind: str | None = None, value: str | None = None) -> int:
        stmt = delete(UserFactRow).where(UserFactRow.user_id == user_id)
        if kind:
            stmt = stmt.where(UserFactRow.kind == kind)
        if value:
            stmt = stmt.where(UserFactRow.value == value)
        result = cast("CursorResult[Any]", await self.s.execute(stmt))
        return result.rowcount or 0
