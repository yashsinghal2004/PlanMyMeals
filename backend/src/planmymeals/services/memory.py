"""Long-term memory: facts the user told us that must outlive a conversation (health conditions, food dislikes).

Stored per user, shown on request ("what do you remember about me?") and erasable ("forget my dislikes")."""

from __future__ import annotations

import re

from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.repositories import FactRepo
from planmymeals.domain.safety import CONDITION_LABELS

CONDITION = "condition"
DISLIKE = "dislike"
MAX_DISLIKES = 30
_CLEAN = re.compile(r"[^a-z ]+")


def normalize_dislike(raw: str) -> str:
    return " ".join(_CLEAN.sub(" ", raw.lower()).split())[:60]


class MemoryService:
    def __init__(self, sm: async_sessionmaker, catalog: FoodCatalog) -> None:
        self.sm, self.catalog = sm, catalog

    async def conditions(self, user_id: str) -> set[str]:
        async with self.sm() as s:
            return {f.value for f in await FactRepo(s).list(user_id, CONDITION)}

    async def dislikes(self, user_id: str) -> list[str]:
        async with self.sm() as s:
            return [f.value for f in await FactRepo(s).list(user_id, DISLIKE)]

    async def disliked_food_ids(self, user_id: str) -> set[str]:
        return {f.id for word in await self.dislikes(user_id) for f in self.catalog.matching(word)}

    async def remember_conditions(self, user_id: str, conditions: set[str]) -> list[str]:
        """Returns the conditions that were newly stored."""
        new = []
        async with self.sm() as s, s.begin():
            repo = FactRepo(s)
            for c in sorted(conditions):
                if c in CONDITION_LABELS and await repo.add(user_id, CONDITION, c):
                    new.append(c)
        return new

    async def remember_dislikes(self, user_id: str, items: list[str]) -> list[str]:
        """Stores only dislikes that match something in the catalogue (so we never invent unusable rules)."""
        added: list[str] = []
        async with self.sm() as s, s.begin():
            repo = FactRepo(s)
            existing = {f.value for f in await repo.list(user_id, DISLIKE)}
            for raw in items:
                word = normalize_dislike(raw)
                if not word or word in existing or len(existing) >= MAX_DISLIKES:
                    continue
                if not self.catalog.matching(word):
                    continue
                if await repo.add(user_id, DISLIKE, word):
                    added.append(word)
                    existing.add(word)
        return added

    async def forget(self, user_id: str, kind: str | None = None, value: str | None = None) -> int:
        async with self.sm() as s, s.begin():
            return await FactRepo(s).remove(user_id, kind, value)

    async def snapshot(self, user_id: str) -> dict[str, list[str]]:
        return {
            "conditions": sorted(await self.conditions(user_id)),
            "dislikes": await self.dislikes(user_id),
        }
