"""At-most-once execution of user actions (a chat turn, a REST or MCP write).

The client names an action with an id it generates once and reuses on every retry. The id is scoped to the signed-in
user. A finished action replays its stored outcome; reusing the id for a different request is rejected; a crashed one
is taken over after its lease and, if it had already written something, reconciled instead of run again."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.core.scope import ACTIVE_ACTION, ActionScope
from planmymeals.db.models import ActionRow, WriteReceiptRow
from planmymeals.services.tracking import IdempotencyConflictError, fingerprint

ACTION_ID_PATTERN = r"^[A-Za-z0-9_\-]{8,64}$"
LEASE_S = 120.0


class ActionBusyError(Exception):
    """The same action is still running."""


@dataclass
class Claim:
    """`state`: new (run it) | retry (earlier attempt saved nothing, run it) | replay (return `outcome`) |
    reconcile (an earlier attempt saved `receipts` but never finished: report them, do not run again)."""

    state: str
    conversation_id: str | None = None
    outcome: dict | None = None
    receipts: list[dict] | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ActionStore:
    def __init__(self, sm: async_sessionmaker, lease_s: float = LEASE_S) -> None:
        self.sm, self.lease_s = sm, lease_s

    async def claim(self, user_id: str, action_id: str, payload: Any, conversation_id: str | None = None) -> Claim:
        print_ = fingerprint(payload)
        lease = _now() + timedelta(seconds=self.lease_s)
        try:
            async with self.sm() as s, s.begin():
                s.add(
                    ActionRow(
                        user_id=user_id,
                        action_id=action_id,
                        fingerprint=print_,
                        status="running",
                        conversation_id=conversation_id,
                        lease_until=lease,
                    )
                )
            return Claim("new", conversation_id)
        except IntegrityError:
            pass
        async with self.sm() as s, s.begin():
            row = await s.get(ActionRow, (user_id, action_id))
            if row is None:  # deleted between the two statements
                raise ActionBusyError
            if row.fingerprint != print_ or (conversation_id and row.conversation_id not in (None, conversation_id)):
                raise IdempotencyConflictError("This action id was already used for a different request.")
            if row.status == "done":
                return Claim("replay", row.conversation_id, outcome=row.outcome)
            taken = await s.execute(  # compare-and-set: only one retry may take over
                update(ActionRow)
                .where(
                    ActionRow.user_id == user_id,
                    ActionRow.action_id == action_id,
                    or_(ActionRow.status == "failed", ActionRow.lease_until < _now()),
                )
                .values(status="running", lease_until=lease)
                .execution_options(synchronize_session=False)
            )
            if not getattr(taken, "rowcount", 0):
                raise ActionBusyError
            saved = await s.execute(
                select(WriteReceiptRow)
                .where(WriteReceiptRow.user_id == user_id, WriteReceiptRow.action_id == action_id)
                .order_by(WriteReceiptRow.created_at)
            )
            receipts = [{"kind": r.kind, **r.result} for r in saved.scalars()]
            state = "reconcile" if receipts else "retry"
            return Claim(state, row.conversation_id, receipts=receipts)

    async def finish(
        self, user_id: str, action_id: str, outcome: dict | None, conversation_id: str | None = None
    ) -> None:
        """`outcome=None` marks the attempt failed, which a retry may run again."""
        values: dict[str, Any] = {"status": "done" if outcome is not None else "failed", "outcome": outcome}
        if conversation_id:
            values["conversation_id"] = conversation_id
        async with self.sm() as s, s.begin():
            await s.execute(
                update(ActionRow)
                .where(ActionRow.user_id == user_id, ActionRow.action_id == action_id)
                .values(**values)
                .execution_options(synchronize_session=False)
            )

    async def once(
        self,
        user_id: str,
        action_id: str | None,
        payload: Any,
        fn: Callable[[list[dict] | None], Awaitable[dict]],
    ) -> dict:
        """Run a non-chat write at most once per action id (no id: a fresh action, so no replay protection).

        `fn` gets None for a normal run, or the receipts of an earlier attempt that saved and then died: it must then
        report them without writing again."""
        action_id = action_id or uuid.uuid4().hex
        claim = await self.claim(user_id, action_id, payload)
        if claim.state == "replay" and claim.outcome is not None:
            return claim.outcome
        token = ACTIVE_ACTION.set(ActionScope(user_id, action_id))
        try:
            result = await fn(claim.receipts if claim.state == "reconcile" else None)
        except BaseException:
            await self.finish(user_id, action_id, None)
            raise
        finally:
            ACTIVE_ACTION.reset(token)
        await self.finish(user_id, action_id, result)
        return result
