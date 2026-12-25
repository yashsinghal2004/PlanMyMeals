"""Fault-tolerance primitives for calls to remote model providers.

* `CircuitBreaker`: closed -> open after N consecutive failures -> half-open probe after a cool-down.
  While open, callers fail fast instead of paying a full timeout (+ SDK retries) on every request to a dead provider.
* `retry_async`: exponential backoff with *full jitter* (AWS Architecture Blog), only for errors that are worth
  retrying (timeouts, connection errors, 429, 5xx). Client errors (400/401/403/404/422) are never retried.

Both take an injectable clock / sleep so they are deterministic to test.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from enum import IntEnum
from typing import TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")


class CircuitOpenError(Exception):
    """Raised instead of calling a provider whose circuit is open."""


class CircuitState(IntEnum):  # numeric so it can be exported as a gauge
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        on_state_change: Callable[[str, CircuitState], None] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.name, self.failure_threshold, self.recovery_s, self._clock = name, failure_threshold, recovery_s, clock
        self._on_change = on_state_change
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        if self._state is CircuitState.OPEN and self._clock() - self._opened_at >= self.recovery_s:
            self._set(CircuitState.HALF_OPEN)
        return self._state

    def _set(self, state: CircuitState) -> None:
        if state is not self._state:
            log.warning("circuit %s: %s -> %s", self.name, self._state.name, state.name)
            self._state = state
            if self._on_change:
                self._on_change(self.name, state)

    def _admit(self) -> bool:
        state = self.state
        if state is CircuitState.CLOSED:
            return True
        if state is CircuitState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True  # exactly one probe request decides whether to close again
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._probe_in_flight = False
        self._set(CircuitState.CLOSED)

    def record_failure(self) -> None:
        self._probe_in_flight = False
        self._failures += 1
        if self._state is CircuitState.HALF_OPEN or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()
            self._set(CircuitState.OPEN)

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        if not self._admit():
            raise CircuitOpenError(f"circuit '{self.name}' is open")
        try:
            result = await fn()
        except asyncio.CancelledError:  # a cancelled request says nothing about provider health
            self._probe_in_flight = False
            raise
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result


def is_retryable(exc: BaseException) -> bool:
    """Timeouts, connection failures, 408/409/429 and 5xx are transient; other 4xx are our bug and never will pass."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    name = type(exc).__name__
    return name in {"APITimeoutError", "APIConnectionError"}  # openai SDK errors without a status code


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_s: float = 0.2,
    cap_s: float = 5.0,
    retryable: Callable[[BaseException], bool] = is_retryable,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
) -> T:
    """Run `fn`, retrying transient failures with full-jitter exponential backoff."""
    rng = rng or random.Random()  # noqa: S311 - jitter, not cryptography
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt == attempts or not retryable(exc):
                raise
            delay = rng.uniform(0, min(cap_s, base_s * 2 ** (attempt - 1)))
            log.info("retrying after %s (attempt %d/%d, sleeping %.2fs)", type(exc).__name__, attempt, attempts, delay)
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
