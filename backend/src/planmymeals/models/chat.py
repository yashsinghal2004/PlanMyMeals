"""Chat request/response models (API layer)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

MAX_MESSAGE_CHARS = 4000


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatOut(BaseModel):
    reply: str
    intent: str
    data: dict | None = None


class StreamChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = Field(
        default=None, max_length=32, description="continue a saved chat; omit to start one"
    )
    action_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_\-]{8,64}$", description="client-generated; reuse it to retry safely"
    )
    clarification_id: str | None = Field(
        default=None, max_length=32, description="answer this specific question; a stale one saves nothing"
    )


class RenameIn(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class ConversationOut(BaseModel):
    id: str
    title: str
    messages: list[dict[str, Any]]
