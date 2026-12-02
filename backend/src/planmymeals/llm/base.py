"""LLM port (interface) plus a resilience wrapper."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Protocol

from planmymeals.domain.models import Allergen, Diet, FoodItem, MealType, Targets
from planmymeals.llm.schemas import PlanProposal, TurnAnalysis

log = logging.getLogger(__name__)


class LLMError(Exception):
    """The provider failed, timed out, refused, or returned unusable output."""


class LLMClient(Protocol):
    name: str

    async def analyze_turn(self, message: str, history: Sequence[str]) -> TurnAnalysis: ...

    async def propose_meals(
        self,
        candidates: Mapping[MealType, Sequence[FoodItem]],
        targets: Targets,
        diet: Diet,
        allergies: Sequence[Allergen],
    ) -> PlanProposal: ...


class FallbackLLM:
    """Try the primary provider; on any failure degrade to the fallback and keep serving."""

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self.primary, self.fallback = primary, fallback
        self.name = f"{primary.name}+fallback:{fallback.name}"
        self.fallback_count = 0

    async def analyze_turn(self, message: str, history: Sequence[str]) -> TurnAnalysis:
        try:
            return await self.primary.analyze_turn(message, history)
        except Exception as exc:  # noqa: BLE001
            self.fallback_count += 1
            log.warning("primary LLM failed in analyze_turn; using fallback", extra={"error": repr(exc)})
            return await self.fallback.analyze_turn(message, history)

    async def propose_meals(
        self,
        candidates: Mapping[MealType, Sequence[FoodItem]],
        targets: Targets,
        diet: Diet,
        allergies: Sequence[Allergen],
    ) -> PlanProposal:
        try:
            return await self.primary.propose_meals(candidates, targets, diet, allergies)
        except Exception as exc:  # noqa: BLE001
            self.fallback_count += 1
            log.warning("primary LLM failed in propose_meals; using fallback", extra={"error": repr(exc)})
            return await self.fallback.propose_meals(candidates, targets, diet, allergies)
