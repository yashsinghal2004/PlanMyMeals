import asyncio
import random

import pytest

from planmymeals.core.metrics import Metrics
from planmymeals.domain.models import Diet
from planmymeals.llm.base import FallbackLLM, LLMError
from planmymeals.llm.resilience import CircuitBreaker, CircuitOpenError, CircuitState, is_retryable, retry_async
from planmymeals.llm.rule_based import RuleBasedLLM


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def _boom():
    raise LLMError("provider down")


async def _ok():
    return "ok"


async def test_breaker_opens_after_threshold_then_fails_fast():
    clock = Clock()
    cb = CircuitBreaker("t", failure_threshold=3, recovery_s=10, clock=clock)
    for _ in range(3):
        with pytest.raises(LLMError):
            await cb.call(_boom)
    assert cb.state is CircuitState.OPEN
    calls = 0

    async def counted():
        nonlocal calls
        calls += 1
        return "x"

    with pytest.raises(CircuitOpenError):
        await cb.call(counted)
    assert calls == 0  # the provider was never touched while open


async def test_breaker_half_open_probe_closes_on_success_and_reopens_on_failure():
    clock = Clock()
    cb = CircuitBreaker("t", failure_threshold=1, recovery_s=10, clock=clock)
    with pytest.raises(LLMError):
        await cb.call(_boom)
    clock.t = 11
    assert cb.state is CircuitState.HALF_OPEN
    with pytest.raises(LLMError):  # failed probe -> straight back to open
        await cb.call(_boom)
    assert cb.state is CircuitState.OPEN
    clock.t = 30
    assert await cb.call(_ok) == "ok"
    assert cb.state is CircuitState.CLOSED


async def test_half_open_admits_only_one_probe():
    clock = Clock()
    cb = CircuitBreaker("t", failure_threshold=1, recovery_s=1, clock=clock)
    with pytest.raises(LLMError):
        await cb.call(_boom)
    clock.t = 2
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
        return "x"

    probe = asyncio.create_task(cb.call(slow))
    await asyncio.sleep(0)
    with pytest.raises(CircuitOpenError):
        await cb.call(_ok)
    gate.set()
    await probe


async def test_success_resets_failure_count():
    cb = CircuitBreaker("t", failure_threshold=3)
    for _ in range(2):
        with pytest.raises(LLMError):
            await cb.call(_boom)
    await cb.call(_ok)
    for _ in range(2):
        with pytest.raises(LLMError):
            await cb.call(_boom)
    assert cb.state is CircuitState.CLOSED


class _Status(Exception):
    def __init__(self, code: int) -> None:
        self.status_code = code


@pytest.mark.parametrize(
    "code,expected", [(429, True), (500, True), (503, True), (408, True), (400, False), (401, False), (422, False)]
)
def test_retryable_classification(code, expected):
    assert is_retryable(_Status(code)) is expected


async def test_retry_backoff_with_jitter_and_success():
    sleeps: list[float] = []
    attempts = 0

    async def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _Status(503)
        return "done"

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    assert await retry_async(flaky, attempts=4, base_s=1, cap_s=10, sleep=fake_sleep, rng=random.Random(1)) == "done"
    assert attempts == 3 and len(sleeps) == 2
    assert 0 <= sleeps[0] <= 1 and 0 <= sleeps[1] <= 2  # full jitter within the exponential envelope


async def test_non_retryable_error_is_raised_immediately():
    attempts = 0

    async def bad_request():
        nonlocal attempts
        attempts += 1
        raise _Status(400)

    with pytest.raises(_Status):
        await retry_async(bad_request, attempts=5, sleep=lambda _d: asyncio.sleep(0))
    assert attempts == 1


class _DeadPrimary:
    name = "dead"

    def __init__(self) -> None:
        self.calls = 0

    async def analyze_turn(self, message, history):
        self.calls += 1
        raise LLMError("timeout")

    async def propose_meals(self, *a, **k):
        self.calls += 1
        raise LLMError("timeout")


async def test_fallback_llm_stops_calling_dead_primary_and_exports_metrics():
    metrics = Metrics()
    primary = _DeadPrimary()
    llm = FallbackLLM(primary, RuleBasedLLM(), CircuitBreaker("llm", failure_threshold=2, recovery_s=60), metrics)
    for _ in range(6):
        out = await llm.analyze_turn("I ate 2 rotis", [])
        assert out.meal_items  # still answered, by the deterministic fallback
    assert primary.calls == 2  # breaker opened after 2 failures; remaining 4 requests never hit the provider
    text = metrics.render().decode()
    assert 'pmm_circuit_state{name="llm"} 2.0' in text
    assert 'pmm_llm_fallbacks_total{op="analyze_turn",reason="circuit_open"} 4.0' in text
    assert Diet.OMNIVORE  # keep import used
