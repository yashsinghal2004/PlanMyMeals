from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.models import MealLogRow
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
from planmymeals.retrieval.hybrid import HybridRetriever, resolve

MIN_SERVINGS, MAX_SERVINGS = 0.1, 20.0
_GRAM_UNITS = {"g", "gm", "gms", "gram", "grams", "ml"}
_SPOON_G = {"tbsp": 15.0, "tsp": 5.0}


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


def _stem(word: str) -> str:
    word = word.lower().strip()
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _serving_count(food: FoodItem, unit: str | None, name: str | None) -> float:
    """How many of the user's counted units make up ONE catalogue serving.

    "2 slices of toast" against a serving of "2 slices" is one serving, not two; "2 idlis" against "2 idlis"
    likewise."""
    m = _SERVING_RE.match(food.serving)
    if not m:
        return 1.0
    count = float(m.group(1))
    noun_words = [
        _stem(w) for w in re.findall(r"[a-z]+", m.group("noun").lower()) if w not in {"of", "pieces", "piece"}
    ]
    if count <= 1 or not noun_words:
        return 1.0
    if unit:
        return count if _stem(unit) in noun_words else 1.0
    # no unit given ("2 idlis"): only trust the serving size if the food the user named is what's being counted
    name_words = {_stem(w) for w in re.findall(r"[a-z]+", (name or "").lower())}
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


class TrackingService:
    def __init__(
        self,
        sm: async_sessionmaker,
        retriever: HybridRetriever,
        catalog: FoodCatalog,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.sm, self.retriever, self.catalog, self.clock = sm, retriever, catalog, clock

    async def resolve(self, items: Sequence[MealItemIn]) -> Resolution:
        out = Resolution()
        for item in await self._expand(items):
            meal_type = item.meal_type or default_meal_type(self.clock())
            result = resolve(await self.retriever.search(item.name, k=6))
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

    async def log(self, user_id: str, items: Sequence[ResolvedItem], day: date | None = None) -> list[int]:
        day = day or self.clock().date()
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
        async with self.sm() as session, session.begin():
            await MealLogRepo(session).add_many(rows)
        return [r.id for r in rows]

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
            entries.append(
                LogEntryOut(
                    id=r.id,
                    meal_type=r.meal_type,
                    food_id=r.food_id,
                    food_name=r.food_name,
                    servings=r.servings,
                    macros=m.rounded(),
                )
            )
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
