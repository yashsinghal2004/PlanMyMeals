"""Saved conversations. Every query is scoped by `user_id`: one user can never read, rename or delete another's chat."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.db.models import ActionRow, ChatMessageRow, ClarificationRow, ConversationRow, FeedbackRow

TITLE_MAX = 80
LIST_LIMIT = 100


def _now() -> datetime:
    return datetime.now(timezone.utc)


def make_title(text: str) -> str:
    """A short, single-line title taken from the first question."""
    title = " ".join((text or "").split())
    return (title[: TITLE_MAX - 1] + "…") if len(title) > TITLE_MAX else (title or "New chat")


class ChatStore:
    def __init__(self, sm: async_sessionmaker) -> None:
        self.sm = sm

    async def create(self, user_id: str, first_message: str = "") -> str:
        async with self.sm() as session, session.begin():
            row = ConversationRow(user_id=user_id, title=make_title(first_message))
            session.add(row)
            await session.flush()
            return row.id

    async def exists(self, user_id: str, conversation_id: str) -> bool:
        async with self.sm() as session:
            return await self._get(session, user_id, conversation_id) is not None

    async def add_message(
        self, user_id: str, conversation_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> None:
        async with self.sm() as session, session.begin():
            conv = await self._get(session, user_id, conversation_id)
            if conv is None:
                raise KeyError(conversation_id)
            session.add(
                ChatMessageRow(conversation_id=conversation_id, user_id=user_id, role=role, content=content, meta=meta)
            )
            conv.updated_at = _now()

    async def messages(self, user_id: str, conversation_id: str) -> list[dict[str, Any]] | None:
        """All messages in order, or None when the conversation does not exist for this user."""
        async with self.sm() as session:
            if await self._get(session, user_id, conversation_id) is None:
                return None
            rows = (
                await session.execute(
                    select(ChatMessageRow)
                    .where(ChatMessageRow.conversation_id == conversation_id, ChatMessageRow.user_id == user_id)
                    .order_by(ChatMessageRow.id)
                )
            ).scalars()
            return [{"role": r.role, "content": r.content, "meta": r.meta or {}} for r in rows]

    async def list(self, user_id: str) -> list[dict[str, Any]]:
        async with self.sm() as session:
            rows = (
                await session.execute(
                    select(ConversationRow)
                    .where(ConversationRow.user_id == user_id)
                    .order_by(ConversationRow.updated_at.desc())
                    .limit(LIST_LIMIT)
                )
            ).scalars()
            return [{"id": r.id, "title": r.title, "updated_at": r.updated_at.isoformat()} for r in rows]

    async def info(self, user_id: str, conversation_id: str) -> dict[str, Any] | None:
        async with self.sm() as session:
            row = await self._get(session, user_id, conversation_id)
            return None if row is None else {"id": row.id, "title": row.title}

    async def rename(self, user_id: str, conversation_id: str, title: str) -> str | None:
        async with self.sm() as session, session.begin():
            row = await self._get(session, user_id, conversation_id)
            if row is None:
                return None
            row.title = make_title(title)
            return row.title

    async def delete(self, user_id: str, conversation_id: str) -> bool:
        async with self.sm() as session, session.begin():
            row = await self._get(session, user_id, conversation_id)
            if row is None:
                return False
            for model in (ChatMessageRow, ActionRow, ClarificationRow, FeedbackRow):  # everything said in this chat
                await session.execute(delete(model).where(model.conversation_id == conversation_id))
            await session.delete(row)
            return True

    async def add_feedback(self, user_id: str, conversation_id: str, rating: str, reason: str | None) -> bool:
        async with self.sm() as session, session.begin():
            if await self._get(session, user_id, conversation_id) is None:
                return False
            session.add(FeedbackRow(user_id=user_id, conversation_id=conversation_id, rating=rating, reason=reason))
            return True

    @staticmethod
    async def _get(session: Any, user_id: str, conversation_id: str) -> ConversationRow | None:
        row = await session.get(ConversationRow, conversation_id)
        return row if row is not None and row.user_id == user_id else None
