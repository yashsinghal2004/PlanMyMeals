"""LLM port (interface) plus a resilience wrapper."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Protocol

from planmymeals.core.metrics import Metrics
from planmymeals.domain.models import Allergen, Diet, FoodItem, MealType, Targets
from planmymeals.llm.resilience import CircuitBreaker, CircuitOpenError, CircuitState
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
    """Primary provider behind a circuit breaker; any failure degrades to the deterministic fallback.

    While the circuit is open the primary is not called at all, so an outage costs microseconds rather than a
    full timeout + retries per request. One probe request is let through after the cool-down to close it again."""

    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient,
        breaker: CircuitBreaker | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self.primary, self.fallback = primary, fallback
        self.metrics = metrics
        self.name = f"{primary.name}+fallback:{fallback.name}"
        self.fallback_count = 0
        self.breaker = breaker or CircuitBreaker("llm", on_state_change=self._export_state)
        if breaker is not None and metrics is not None:
            breaker._on_change = self._export_state  # noqa: SLF001 - wire the gauge into an injected breaker
        self._export_state(self.breaker.name, self.breaker.state)

    def _export_state(self, name: str, state: CircuitState) -> None:
        if self.metrics:
            self.metrics.circuit_state.labels(name).set(int(state))

    async def _run(self, op: str, primary_call, fallback_call):  # type: ignore[no-untyped-def]
        try:
            result = await self.breaker.call(primary_call)
        except Exception as exc:  # noqa: BLE001 - provider errors, bad output and an open circuit all degrade
            reason = "circuit_open" if isinstance(exc, CircuitOpenError) else type(exc).__name__
            self.fallback_count += 1
            if self.metrics:
                self.metrics.llm_fallbacks.labels(op, reason).inc()
                self.metrics.llm_calls.labels(op, "fallback").inc()
            log.warning(
                "primary LLM failed in %s (%s); using fallback", op, reason, extra={"error": type(exc).__name__}
            )
            return await fallback_call()
        if self.metrics:
            self.metrics.llm_calls.labels(op, "ok").inc()
        return result

    async def analyze_turn(self, message: str, history: Sequence[str]) -> TurnAnalysis:
        return await self._run(
            "analyze_turn",
            lambda: self.primary.analyze_turn(message, history),
            lambda: self.fallback.analyze_turn(message, history),
        )

    async def propose_meals(
        self,
        candidates: Mapping[MealType, Sequence[FoodItem]],
        targets: Targets,
        diet: Diet,
        allergies: Sequence[Allergen],
    ) -> PlanProposal:
        return await self._run(
            "propose_meals",
            lambda: self.primary.propose_meals(candidates, targets, diet, allergies),
            lambda: self.fallback.propose_meals(candidates, targets, diet, allergies),
        )
