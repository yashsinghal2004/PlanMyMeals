from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from planmymeals.core.metrics import Metrics
from planmymeals.core.scope import ACTIVE_ACTION
from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.models import ClarificationRow, MealLogRow, WriteReceiptRow
from planmymeals.db.repositories import MealLogRepo
from planmymeals.domain.models import (
    AmbiguousItem,
    FoodItem,
    Macros,
    MealItemIn,
    MealType,
    ResolvedItem,
    Targets,
)
from planmymeals.monitoring.store import Monitor
from planmymeals.retrieval.hybrid import HybridRetriever, resolve
from planmymeals.retrieval.text import stem, tokenize

MIN_SERVINGS, MAX_SERVINGS = 0.1, 20.0
_GRAM_UNITS = {"g", "gm", "gms", "gram", "grams", "ml"}
_SPOON_G = {"tbsp": 15.0, "tsp": 5.0}

log = logging.getLogger(__name__)


class IdempotencyConflictError(Exception):
    """The same idempotency key was used for a different write."""


class WriteFailedError(Exception):
    """The write did not commit: nothing was saved."""


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def default_meal_type(now: datetime) -> MealType:
    hour = now.hour
    if hour < 11:
        return MealType.BREAKFAST
    if hour < 15:
        return MealType.LUNCH
    if hour < 18:
        return MealType.SNACK
    return MealType.DINNER


_SERVING_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?P<noun>.*)$")


def _serving_count(food: FoodItem, unit: str | None, name: str | None) -> float:
    """How many of the user's counted units make up ONE catalogue serving.

    "2 slices of toast" against a serving of "2 slices" is one serving, not two; "2 idlis" against "2 idlis"
    likewise."""
    m = _SERVING_RE.match(food.serving)
    if not m:
        return 1.0
    count = float(m.group(1))
    words = [stem(w) for w in re.findall(r"[a-z]+", m.group("noun").lower()) if w != "of"]
    noun_words = [w for w in words if w != stem("pieces")]
    if count <= 1 or not words:
        return 1.0
    if unit and stem(unit) == stem("pieces"):  # "6 pieces" of a "6 pieces" serving, "2 pieces" of "2 idlis"
        return count
    if not noun_words:  # serving "3 pieces": a bare number counts pieces, a bowl or plate is one serving
        return 1.0 if unit else count
    if unit:
        return count if stem(unit) in noun_words else 1.0
    # no unit given ("2 idlis"): only trust the serving size if the food the user named is what's being counted
    name_words = {stem(w) for w in re.findall(r"[a-z]+", (name or "").lower())}
    return count if name_words & set(noun_words) else 1.0


_LITRE_UNITS = {"l", "lt", "ltr", "liter", "liters", "litre", "litres"}


def to_servings(food: FoodItem, quantity: float | None, unit: str | None, name: str | None = None) -> float:
    """Convert "2 rotis" / "200 g paneer" / "1 tbsp hummus" to a number of catalogue servings."""
    if quantity is None:
        return 1.0
    unit = (unit or "").lower()
    if unit in _GRAM_UNITS:
        return quantity / food.serving_g
    if unit == "kg" or unit in _LITRE_UNITS:
        return quantity * 1000 / food.serving_g
    if unit in _SPOON_G:
        return quantity * _SPOON_G[unit] / food.serving_g
    return quantity / _serving_count(food, unit or None, name)


class LogEntryOut(BaseModel):
    id: int
    meal_type: str
    food_id: str
    food_name: str
    servings: float
    macros: Macros


class DaySummary(BaseModel):
    date: date
    entries: list[LogEntryOut]
    totals: Macros
    by_meal: dict[str, Macros]
    targets: Targets | None = None
    remaining: Macros | None = None


class Resolution(BaseModel):
    resolved: list[ResolvedItem] = []
    ambiguous: list[AmbiguousItem] = []
    not_found: list[str] = []


def _entry(r: MealLogRow) -> LogEntryOut:
    return LogEntryOut(
        id=r.id,
        meal_type=r.meal_type,
        food_id=r.food_id,
        food_name=r.food_name,
        servings=r.servings,
        macros=Macros(calories=r.calories, protein_g=r.protein_g, carbs_g=r.carbs_g, fat_g=r.fat_g).rounded(),
    )


class TrackingService:
    def __init__(
        self,
        sm: async_sessionmaker,
        retriever: HybridRetriever,
        catalog: FoodCatalog,
        clock: Callable[[], datetime] = datetime.now,
        monitor: Monitor | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.sm, self.retriever, self.catalog, self.clock = sm, retriever, catalog, clock
        self.monitor, self.metrics = monitor, metrics

    async def resolve(self, items: Sequence[MealItemIn]) -> Resolution:
        out = Resolution()
        for item in await self._expand(items):
            meal_type = item.meal_type or default_meal_type(self.clock())
            result = resolve(await self.retriever.search(item.name, k=6))
            if self.monitor:
                best = result.best
                self.monitor.record_retrieval(
                    result.status, best.fuzzy if best else None, best.confidence if best else None
                )
            if result.status == "not_found" or result.best is None:
                out.not_found.append(item.name)
            elif result.status == "resolved":
                food = result.best.food
                servings = to_servings(food, item.quantity, item.unit, item.name)
                if not MIN_SERVINGS <= servings <= MAX_SERVINGS:
                    out.not_found.append(f"{item.name} (quantity out of range)")
                    continue
                out.resolved.append(ResolvedItem(food=food, servings=round(servings, 2), meal_type=meal_type))
            else:
                # Servings are computed once the user picks the option, since units depend on the food.
                out.ambiguous.append(
                    AmbiguousItem(
                        query=item.name,
                        options=[h.food for h in result.hits],
                        servings=1.0,
                        quantity=item.quantity,
                        unit=item.unit,
                        meal_type=meal_type,
                    )
                )
        return out

    async def _expand(self, items: Sequence[MealItemIn]) -> list[MealItemIn]:
        """Split "idlis with sambar" into two foods, but only when the whole phrase isn't already one catalogue dish."""
        out: list[MealItemIn] = []
        for item in items:
            parts = re.split(r"\s+(?:with|along with|alongside)\s+", item.name, maxsplit=1, flags=re.I)
            if len(parts) == 2 and all(p.strip() for p in parts):
                whole = resolve(await self.retriever.search(item.name, k=6))
                if whole.status != "resolved":
                    first = item.model_copy(update={"name": parts[0].strip()})
                    second = MealItemIn(name=parts[1].strip(), meal_type=item.meal_type)
                    out += [first, second]
                    continue
            out.append(item)
        return out

    # ------------------------------------------------------------------ writes
    async def _write(
        self,
        user_id: str,
        kind: str,
        payload: Any,
        apply: Callable[[AsyncSession], Awaitable[dict]],
        key: str | None = None,
    ) -> tuple[dict, bool]:
        """Run one logical write at most once. Returns (result, was_already_done).

        The receipt is flushed before the data, inside the same transaction: a concurrent duplicate fails on the
        primary key and rolls back. If the commit raises, the receipt is read back to learn what actually happened."""
        scope = ACTIVE_ACTION.get()
        mine = scope if scope and scope.user_id == user_id else None
        print_ = fingerprint(payload)
        if key is None:  # inside an action, the same write repeated by a model or a retry is one write
            key = f"{mine.action_id}:{kind}:{print_[:32]}" if mine else uuid.uuid4().hex
        token = uuid.uuid4().hex
        if previous := await self._receipt(user_id, key):
            return self._replayed(previous, kind, print_)
        started = time.perf_counter()
        span = trace.get_tracer("planmymeals").start_span("pmm.db.write", attributes={"pmm.write.kind": kind})

        async def commit() -> dict:
            async with self.sm() as session, session.begin():
                receipt = WriteReceiptRow(
                    user_id=user_id,
                    op_key=key,
                    action_id=mine.action_id if mine else None,
                    kind=kind,
                    fingerprint=print_,
                    result={"token": token},
                )
                session.add(receipt)
                await session.flush()
                result = await apply(session)
                receipt.result = {**result, "token": token}
                return result

        transaction = asyncio.ensure_future(commit())
        try:
            result = await asyncio.shield(transaction)
        except asyncio.CancelledError:
            # A turn timeout must not leave a saved row unrecorded: let the transaction finish, note it, then cancel.
            with contextlib.suppress(Exception):
                saved = await transaction
                self._count(kind, "committed")
                if mine:
                    mine.writes.append({"kind": kind, **saved})
            raise
        except IntegrityError:
            if previous := await self._receipt(user_id, key):  # another request with this key won the race
                return self._replayed(previous, kind, print_)
            self._count(kind, "failed")
            raise WriteFailedError(kind) from None
        except Exception as exc:
            previous = await self._receipt(user_id, key)  # did it commit even though we saw an error?
            if previous is None or previous.result.get("token") != token:
                self._count(kind, "failed")
                log.warning("write failed", extra={"kind": kind, "error": type(exc).__name__})
                raise WriteFailedError(kind) from exc
            self._count(kind, "reconciled")
            result = previous.result
        else:
            self._count(kind, "committed")
        finally:
            span.end()
        if self.metrics:
            self.metrics.write_latency.labels(kind).observe(time.perf_counter() - started)
        if mine:
            mine.writes.append({"kind": kind, **result})
        return result, False

    async def _receipt(self, user_id: str, key: str) -> WriteReceiptRow | None:
        async with self.sm() as session:
            return await session.get(WriteReceiptRow, (user_id, key))

    def _replayed(self, previous: WriteReceiptRow, kind: str, print_: str) -> tuple[dict, bool]:
        if previous.fingerprint != print_ or previous.kind != kind:
            raise IdempotencyConflictError("This idempotency key was already used for a different request.")
        self._count(kind, "duplicate_prevented")
        if scope := ACTIVE_ACTION.get():
            scope.duplicates_prevented += 1
        return previous.result, True

    def _count(self, kind: str, outcome: str) -> None:
        if self.metrics:
            self.metrics.writes.labels(kind, outcome).inc()

    async def log(
        self, user_id: str, items: Sequence[ResolvedItem], day: date | None = None, *, key: str | None = None
    ) -> list[int]:
        """Save the items (all or none) and return their ids; a replay returns the ids of the first call."""
        day = day or self.clock().date()
        payload = {"day": day, "items": [[i.food.id, i.servings, str(i.meal_type)] for i in items]}

        async def apply(session: AsyncSession) -> dict:
            rows = [
                MealLogRow(
                    user_id=user_id,
                    log_date=day,
                    meal_type=str(i.meal_type),
                    food_id=i.food.id,
                    food_name=i.food.name,
                    servings=i.servings,
                    calories=i.macros.calories,
                    protein_g=i.macros.protein_g,
                    carbs_g=i.macros.carbs_g,
                    fat_g=i.macros.fat_g,
                )
                for i in items
            ]
            await MealLogRepo(session).add_many(rows)
            return {
                "ids": [r.id for r in rows],
                "day": day.isoformat(),
                "items": [f"{r.servings:g} x {r.food_name} ({r.meal_type})" for r in rows],
            }

        result, _ = await self._write(user_id, "log", payload, apply, key)
        return list(result["ids"])

    async def undo_last(self, user_id: str, day: date | None = None) -> tuple[LogEntryOut | None, bool]:
        """Remove the newest entry of the day. One removal per action: a retry never takes a second entry."""
        day = day or self.clock().date()
        scope = ACTIVE_ACTION.get()
        key = f"{scope.action_id}:remove" if scope and scope.user_id == user_id else None
        if key and (previous := await self._receipt(user_id, key)):
            result, _ = self._replayed(previous, "remove", previous.fingerprint)
            return LogEntryOut.model_validate(result["entry"]), True
        entries = (await self.day_summary(user_id, day, None)).entries
        if not entries:
            return None, False
        last = max(entries, key=lambda e: e.id)

        async def apply(session: AsyncSession) -> dict:
            if not await MealLogRepo(session).delete(user_id, last.id):
                raise WriteFailedError("remove")  # someone else removed it first: roll the receipt back too
            return {"entry": last.model_dump(mode="json"), "items": [f"{last.servings:g} x {last.food_name}"]}

        _, duplicate = await self._write(user_id, "remove", {"day": day}, apply, key)
        return last, duplicate

    async def update(
        self,
        user_id: str,
        log_id: int,
        *,
        servings: float | None = None,
        food: FoodItem | None = None,
        meal_type: MealType | None = None,
    ) -> LogEntryOut | None:
        """Correct one of the user's entries in place. Returns None if it is not theirs or does not exist."""
        if servings is not None and not MIN_SERVINGS <= servings <= MAX_SERVINGS:
            raise ValueError(f"servings must be between {MIN_SERVINGS} and {MAX_SERVINGS}")
        async with self.sm() as session:
            row = await MealLogRepo(session).get(user_id, log_id)
        if row is None:
            return None
        food = food or self.catalog.get(row.food_id)
        new_servings = row.servings if servings is None else round(servings, 2)
        payload = [log_id, food.id if food else row.food_id, new_servings, str(meal_type or row.meal_type)]

        async def apply(session: AsyncSession) -> dict:
            current = await MealLogRepo(session).get(user_id, log_id)
            if current is None:
                raise WriteFailedError("update")
            if food:  # macros always come from the catalogue, never from the caller
                macros = food.macros.scaled(new_servings)
                current.food_id, current.food_name = food.id, food.name
                current.calories, current.protein_g = macros.calories, macros.protein_g
                current.carbs_g, current.fat_g = macros.carbs_g, macros.fat_g
            current.servings = new_servings
            current.meal_type = str(meal_type or current.meal_type)
            await session.flush()
            entry = _entry(current)
            return {"entry": entry.model_dump(mode="json"), "items": [f"{entry.servings:g} x {entry.food_name}"]}

        scope = ACTIVE_ACTION.get()
        key = f"{scope.action_id}:update:{fingerprint(payload)[:32]}" if scope else None
        result, _ = await self._write(user_id, "update", payload, apply, key)
        return LogEntryOut.model_validate(result["entry"])

    async def find_entry(self, user_id: str, food_query: str, day: date | None = None) -> LogEntryOut | None:
        """The newest entry of the day that the words refer to ("roti" -> "Plain Roti")."""
        entries = (await self.day_summary(user_id, day or self.clock().date(), None)).entries
        wanted = set(tokenize(food_query))
        if not wanted:
            return None
        for entry in sorted(entries, key=lambda e: e.id, reverse=True):
            food = self.catalog.get(entry.food_id)
            names = food.names if food else (entry.food_name,)
            if any(wanted <= set(tokenize(n)) for n in names):
                return entry
        return None

    # ------------------------------------------------------------------ clarifications
    async def ask(self, user_id: str, ambiguous: Sequence[AmbiguousItem], day: date) -> None:
        """Remember an unanswered "which one?" so code (not a model) applies the answer, exactly once."""
        scope = ACTIVE_ACTION.get()
        conversation = scope.conversation_id if scope else ""
        action_id = scope.action_id if scope else None
        items = [
            {
                "query": a.query,
                "option_ids": [o.id for o in a.options],
                "servings": a.servings,
                "quantity": a.quantity,
                "unit": a.unit,
                "meal_type": str(a.meal_type),
            }
            for a in ambiguous
        ]
        async with self.sm() as session, session.begin():
            for row in await self._open_rows(session, user_id, conversation):
                if action_id and row.action_id == action_id:  # a second tool call of the same turn
                    known = [q["query"] for q in row.queue]
                    row.queue = [*row.queue, *[i for i in items if i["query"] not in known]]
                    return
                row.status = "closed"
            session.add(
                ClarificationRow(
                    user_id=user_id, conversation_id=conversation, action_id=action_id, queue=items, log_date=day
                )
            )

    @staticmethod
    async def _open_rows(session: AsyncSession, user_id: str, conversation: str) -> list[ClarificationRow]:
        stmt = select(ClarificationRow).where(
            ClarificationRow.user_id == user_id,
            ClarificationRow.conversation_id == conversation,
            ClarificationRow.status == "open",
        )
        return list((await session.execute(stmt)).scalars())

    async def open_question(self, user_id: str, conversation: str) -> ClarificationRow | None:
        async with self.sm() as session:
            rows = await self._open_rows(session, user_id, conversation)
        return rows[-1] if rows else None

    async def advance_question(self, question_id: str, answered: int) -> None:
        async with self.sm() as session, session.begin():
            row = await session.get(ClarificationRow, question_id)
            if row is not None and row.status == "open" and row.position == answered:
                row.position = answered + 1
                if row.position >= len(row.queue):
                    row.status = "closed"

    async def close_questions(self, user_id: str, conversation: str) -> None:
        async with self.sm() as session, session.begin():
            for row in await self._open_rows(session, user_id, conversation):
                row.status = "closed"

    async def entry_day(self, user_id: str, log_id: int) -> date:
        async with self.sm() as session:
            row = await MealLogRepo(session).get(user_id, log_id)
        return row.log_date if row else self.clock().date()

    async def day_summary(self, user_id: str, day: date, targets: Targets | None) -> DaySummary:
        async with self.sm() as session:
            rows = await MealLogRepo(session).for_day(user_id, day)
        totals = Macros()
        by_meal: dict[str, Macros] = {}
        entries = []
        for r in rows:
            m = Macros(calories=r.calories, protein_g=r.protein_g, carbs_g=r.carbs_g, fat_g=r.fat_g)
            totals = totals + m
            by_meal[r.meal_type] = by_meal.get(r.meal_type, Macros()) + m
            entries.append(_entry(r))
        remaining = None
        if targets:
            remaining = Macros(
                calories=targets.calories - totals.calories,
                protein_g=targets.protein_g - totals.protein_g,
                carbs_g=targets.carbs_g - totals.carbs_g,
                fat_g=targets.fat_g - totals.fat_g,
            ).rounded()
        return DaySummary(
            date=day,
            entries=entries,
            totals=totals.rounded(),
            by_meal={k: v.rounded() for k, v in by_meal.items()},
            targets=targets,
            remaining=remaining,
        )

    async def history(self, user_id: str, days: int = 7) -> dict[date, Macros]:
        end = self.clock().date()
        async with self.sm() as session:
            totals = await MealLogRepo(session).daily_totals(user_id, end - timedelta(days=days - 1), end)
        return {d: m.rounded() for d, m in totals.items()}

    async def frequent_foods(self, user_id: str, limit: int = 8, days: int = 60) -> list[FoodItem]:
        """The user's most-logged foods, for one-tap logging. Foods no longer in the catalogue are skipped."""
        since = self.clock().date() - timedelta(days=days)
        async with self.sm() as session:
            ids = await MealLogRepo(session).frequent_food_ids(user_id, since, limit)
        return [f for i in ids if (f := self.catalog.get(i)) is not None]

    async def delete(self, user_id: str, log_id: int) -> bool:
        async with self.sm() as session, session.begin():
            return await MealLogRepo(session).delete(user_id, log_id)
