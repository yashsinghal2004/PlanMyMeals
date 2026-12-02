from __future__ import annotations

from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.db.repositories import ProfileRepo
from planmymeals.domain.models import Profile, Targets, merge_profile
from planmymeals.domain.nutrition import compute_targets


class ProfileService:
    def __init__(self, sm: async_sessionmaker) -> None:
        self.sm = sm

    async def get(self, user_id: str) -> Profile:
        async with self.sm() as session:
            return await ProfileRepo(session).get(user_id)

    async def update(self, user_id: str, updates: dict[str, object]) -> tuple[Profile, dict[str, str]]:
        """Validate-then-store. Invalid fields are returned in `rejected`, never persisted."""
        async with self.sm() as session, session.begin():
            repo = ProfileRepo(session)
            profile, rejected = merge_profile(await repo.get(user_id), updates)
            await repo.save(user_id, profile)
        return profile, rejected

    async def targets(self, user_id: str) -> Targets | None:
        profile = await self.get(user_id)
        return compute_targets(profile) if profile.is_complete else None
