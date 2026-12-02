from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.repositories import PlanRepo
from planmymeals.domain.models import MealPlan, MealType, Profile, Targets
from planmymeals.domain.nutrition import MIN_CALORIES, compute_targets
from planmymeals.domain.planner import MEAL_ORDER, build_plan, verify_plan
from planmymeals.domain.safety import evaluate_plan_gate
from planmymeals.llm.base import LLMClient
from planmymeals.services.memory import MemoryService

log = logging.getLogger(__name__)

MAX_PLAN_DAYS = 7
REPEAT_WINDOW_DAYS = 2  # prefer not to repeat foods from the previous N days


@dataclass
class PlanOutcome:
    plans: list[MealPlan] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def plan(self) -> MealPlan | None:
        """Day 1 (kept for single-day callers)."""
        return self.plans[0] if self.plans else None


class PlanningService:
    def __init__(
        self,
        sm: async_sessionmaker,
        catalog: FoodCatalog,
        llm: LLMClient,
        clock: Callable[[], datetime] = datetime.now,
        memory: MemoryService | None = None,
    ) -> None:
        self.sm, self.catalog, self.llm, self.clock = sm, catalog, llm, clock
        self.memory = memory

    async def generate(
        self, user_id: str, profile: Profile, days: int = 1, max_kcal: float | None = None
    ) -> PlanOutcome:
        """Plan `days` consecutive days. Every day passes the safety gate and the independent verifier.

        `max_kcal` lets a user ask for a lower daily budget ("under 1800 calories"); it can never go below the
        safety minimum and never above their own target."""
        days = max(1, min(days, MAX_PLAN_DAYS))
        conditions = await self.memory.conditions(user_id) if self.memory else set()
        gate = evaluate_plan_gate(profile, conditions)
        if not gate.allowed:
            return PlanOutcome(blocked_reasons=gate.reasons)

        targets = compute_targets(profile)
        notes = list(gate.notes)
        if max_kcal is not None:
            targets, cap_note = _apply_cap(targets, max_kcal, profile)
            notes.append(cap_note)
        catalog = self.catalog
        if self.memory and (excluded := await self.memory.disliked_food_ids(user_id)):
            narrowed = self.catalog.without(excluded)
            if all(
                narrowed.allowed_for(profile.diet, profile.allergies, mt)
                for mt in MEAL_ORDER
                if self.catalog.allowed_for(profile.diet, profile.allergies, mt)
            ):
                catalog = narrowed
                notes.append("Left out foods you told me you dislike.")
            else:
                notes.append(
                    "I couldn't honour all your food dislikes without leaving a meal empty, so I ignored them."
                )
        base = self.clock().isoformat()
        plans: list[MealPlan] = []
        for i in range(days):
            seed = int(hashlib.sha256(f"{user_id}:{base}:{i}".encode()).hexdigest()[:8], 16)
            recent = {item.food_id for p in plans[-REPEAT_WINDOW_DAYS:] for m in p.meals for item in m.items}
            # The LLM only proposes day 1 (bounded cost); later days use the deterministic planner for variety.
            proposal = await self._propose(profile, targets, catalog) if i == 0 else None
            plan = self._build_verified(profile, targets, seed, proposal, recent, catalog)
            if not plan.meals:
                return PlanOutcome(blocked_reasons=["No foods match your diet and allergies."])
            plans.append(plan)

        payload = plans[0].model_dump(mode="json")
        if len(plans) > 1:  # day 1 stays a plain MealPlan so `latest()` and older readers keep working
            payload["extra_days"] = [p.model_dump(mode="json") for p in plans[1:]]
        async with self.sm() as session, session.begin():
            await PlanRepo(session).save(user_id, payload)
        return PlanOutcome(plans=plans, notes=notes)

    def _build_verified(
        self,
        profile: Profile,
        targets: Targets,
        seed: int,
        proposal: dict[MealType, list[str]] | None,
        recent: set[str],
        catalog: FoodCatalog | None = None,
    ) -> MealPlan:
        catalog = catalog or self.catalog
        plan = build_plan(profile, targets, catalog, seed=seed, proposal=proposal, avoid=recent)
        violations = verify_plan(plan, profile.diet, profile.allergies, catalog)
        if violations:  # defence in depth: discard the LLM's contribution entirely
            log.warning("plan failed verification; regenerating algorithmically", extra={"v": violations})
            plan = build_plan(profile, targets, catalog, seed=seed, proposal=None, avoid=recent)
            violations = verify_plan(plan, profile.diet, profile.allergies, catalog)
            if violations:
                raise RuntimeError(f"algorithmic plan violated constraints: {violations}")
        return plan

    async def latest(self, user_id: str) -> MealPlan | None:
        plans = await self.latest_days(user_id)
        return plans[0] if plans else None

    async def latest_days(self, user_id: str) -> list[MealPlan]:
        async with self.sm() as session:
            payload = await PlanRepo(session).latest(user_id)
        if not payload:
            return []
        extra = payload.get("extra_days", [])
        return [MealPlan.model_validate(payload), *(MealPlan.model_validate(p) for p in extra)]

    async def _propose(self, profile: Profile, targets, catalog: FoodCatalog) -> dict[MealType, list[str]] | None:  # type: ignore[no-untyped-def]
        candidates = {
            mt: pool for mt in MEAL_ORDER if (pool := catalog.allowed_for(profile.diet, profile.allergies, mt))
        }
        try:
            proposal = await self.llm.propose_meals(candidates, targets, profile.diet, profile.allergies)
        except Exception:  # noqa: BLE001 - planning must never fail because the LLM did
            log.warning("LLM proposal failed; using algorithmic planner", exc_info=True)
            return None
        return {m.meal_type: m.food_ids for m in proposal.meals}


def _apply_cap(targets: Targets, cap: float, profile: Profile) -> tuple[Targets, str]:
    """Lower the day's calories to the user's requested budget, scaling macros; never below the safety minimum."""
    floor = MIN_CALORIES[profile.sex] if profile.sex else 1200
    if cap >= targets.calories:
        return (
            targets,
            f"Your target is {targets.calories} kcal, already within the {cap:.0f} kcal limit you asked for.",
        )
    effective = max(cap, floor)
    scale = effective / targets.calories
    capped = targets.model_copy(
        update={
            "calories": round(effective),
            "protein_g": round(targets.protein_g * scale),
            "carbs_g": round(targets.carbs_g * scale),
            "fat_g": round(targets.fat_g * scale),
        }
    )
    if effective > cap:
        return capped, f"{cap:.0f} kcal is below the {floor} kcal safety minimum, so I planned {floor} kcal."
    return capped, f"Planned within the {cap:.0f} kcal limit you asked for."
