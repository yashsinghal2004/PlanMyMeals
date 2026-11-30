from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.ext.asyncio import async_sessionmaker

from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.repositories import PlanRepo
from planmymeals.domain.models import MealPlan, MealType, Profile
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.planner import MEAL_ORDER, build_plan, verify_plan
from planmymeals.domain.safety import evaluate_plan_gate
from planmymeals.llm.base import LLMClient

log = logging.getLogger(__name__)


@dataclass
class PlanOutcome:
    plan: MealPlan | None = None
    blocked_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class PlanningService:
    def __init__(
        self,
        sm: async_sessionmaker,
        catalog: FoodCatalog,
        llm: LLMClient,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.sm, self.catalog, self.llm, self.clock = sm, catalog, llm, clock

    async def generate(self, user_id: str, profile: Profile) -> PlanOutcome:
        gate = evaluate_plan_gate(profile)
        if not gate.allowed:
            return PlanOutcome(blocked_reasons=gate.reasons)

        targets = compute_targets(profile)
        seed = int(hashlib.sha256(f"{user_id}:{self.clock().isoformat()}".encode()).hexdigest()[:8], 16)

        proposal = await self._propose(profile, targets)
        plan = build_plan(profile, targets, self.catalog, seed=seed, proposal=proposal)
        violations = verify_plan(plan, profile.diet, profile.allergies, self.catalog)
        if violations:  # defence in depth: discard the LLM's contribution entirely
            log.warning("plan failed verification; regenerating algorithmically", extra={"v": violations})
            plan = build_plan(profile, targets, self.catalog, seed=seed, proposal=None)
            violations = verify_plan(plan, profile.diet, profile.allergies, self.catalog)
            if violations:
                raise RuntimeError(f"algorithmic plan violated constraints: {violations}")

        if not plan.meals:
            return PlanOutcome(blocked_reasons=["No foods match your diet and allergies."])

        async with self.sm() as session, session.begin():
            await PlanRepo(session).save(user_id, plan.model_dump(mode="json"))
        return PlanOutcome(plan=plan, notes=gate.notes)

    async def latest(self, user_id: str) -> MealPlan | None:
        async with self.sm() as session:
            payload = await PlanRepo(session).latest(user_id)
        return MealPlan.model_validate(payload) if payload else None

    async def _propose(self, profile: Profile, targets) -> dict[MealType, list[str]] | None:  # type: ignore[no-untyped-def]
        candidates = {
            mt: pool for mt in MEAL_ORDER if (pool := self.catalog.allowed_for(profile.diet, profile.allergies, mt))
        }
        try:
            proposal = await self.llm.propose_meals(candidates, targets, profile.diet, profile.allergies)
        except Exception:  # noqa: BLE001 - planning must never fail because the LLM did
            log.warning("LLM proposal failed; using algorithmic planner", exc_info=True)
            return None
        return {m.meal_type: m.food_ids for m in proposal.meals}
