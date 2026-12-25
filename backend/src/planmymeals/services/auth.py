from __future__ import annotations

from collections.abc import Awaitable, Callable

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.core.config import Settings
from planmymeals.core.security import create_access_token, hash_password, verify_password
from planmymeals.db.models import ConversationRow
from planmymeals.db.repositories import UserRepo

_DUMMY_HASH = hash_password("timing-equaliser")  # verified for unknown emails to blunt user enumeration


class EmailTakenError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


class AuthService:
    def __init__(
        self,
        sm: async_sessionmaker,
        settings: Settings,
        purge: Callable[[str, list[str]], Awaitable[None]] | None = None,
    ) -> None:
        self.sm, self.settings, self.purge = sm, settings, purge

    def _token(self, user_id: str) -> str:
        return create_access_token(user_id, self.settings.resolved_jwt_secret, self.settings.jwt_ttl_minutes)

    async def register(self, email: str, password: str) -> str:
        try:
            async with self.sm() as session, session.begin():
                user = await UserRepo(session).create(email, hash_password(password))
        except IntegrityError as exc:
            raise EmailTakenError(email) from exc
        return self._token(user.id)

    async def login(self, email: str, password: str) -> str:
        async with self.sm() as session:
            user = await UserRepo(session).by_email(email)
        ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
        if not user or not ok:
            raise InvalidCredentialsError
        return self._token(user.id)

    async def delete_account(self, user_id: str) -> None:
        async with self.sm() as session, session.begin():
            stmt = select(ConversationRow.id).where(ConversationRow.user_id == user_id)
            conversations = list((await session.execute(stmt)).scalars())
            await UserRepo(session).delete_everything(user_id)
        if self.purge:  # the chat checkpoints live in a second store
            await self.purge(user_id, conversations)
