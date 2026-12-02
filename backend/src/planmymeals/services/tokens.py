"""Long-lived, revocable API tokens (used by the MCP server).

Why not just a longer JWT? A JWT cannot be revoked before it expires. These tokens are random secrets stored only
as a SHA-256 digest (they carry 256 bits of entropy, so a fast hash is appropriate), checked against the database on
use, and expire or get revoked independently of the 12-hour login JWT.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.db.models import ApiTokenRow
from planmymeals.db.repositories import ApiTokenRepo, UserRepo

PREFIX = "pmm_"
MAX_TOKENS_PER_USER = 20


class TokenLimitError(Exception):
    pass


@dataclass(frozen=True)
class IssuedToken:
    id: str
    secret: str  # shown exactly once
    expires_at: datetime | None


def is_api_token(value: str) -> bool:
    return value.startswith(PREFIX)


def digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)  # SQLite drops tzinfo


class TokenService:
    def __init__(
        self, sm: async_sessionmaker, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    ) -> None:
        self.sm, self.clock = sm, clock

    async def issue(self, user_id: str, name: str, days: int | None = 90) -> IssuedToken:
        secret = PREFIX + secrets.token_urlsafe(32)
        expires = self.clock() + timedelta(days=days) if days else None
        async with self.sm() as session, session.begin():
            repo = ApiTokenRepo(session)
            active = [t for t in await repo.for_user(user_id) if t.revoked_at is None]
            if len(active) >= MAX_TOKENS_PER_USER:
                raise TokenLimitError("too many active tokens; revoke one first")
            row = ApiTokenRow(user_id=user_id, name=name[:60], token_hash=digest(secret), expires_at=expires)
            await repo.add(row)
        return IssuedToken(id=row.id, secret=secret, expires_at=expires)

    async def verify(self, secret: str) -> str | None:
        """Return the owning user id, or None if unknown, revoked, expired, or the account is gone."""
        async with self.sm() as session:
            row = await ApiTokenRepo(session).by_hash(digest(secret))
            if row is None or row.revoked_at is not None:
                return None
            if row.expires_at is not None and _utc(row.expires_at) <= self.clock():
                return None
            if await UserRepo(session).get(row.user_id) is None:
                return None
            return row.user_id

    async def revoke(self, user_id: str, token_id: str) -> bool:
        async with self.sm() as session, session.begin():
            return await ApiTokenRepo(session).revoke(user_id, token_id, self.clock())

    async def list(self, user_id: str) -> list[ApiTokenRow]:
        async with self.sm() as session:
            return await ApiTokenRepo(session).for_user(user_id)
