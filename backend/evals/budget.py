"""One allowance for every outbound model request of an evaluation run, enforced where the request leaves.

The agent, the preflight, the offline fallback's parser and planner, and every retry all send through
`BudgetedTransport`, which reserves a call *before* each attempt. A failed attempt still counts. The network never
sees request N+1. Production code does not use this module: only the eval builds its model clients with it."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields
from typing import Any

try:  # the SDK ships its own httpx fork in recent releases
    import httpx2 as httpx
except ImportError:  # pragma: no cover - older SDK
    import httpx  # type: ignore[no-redef]

TRANSIENT = frozenset({429, 500, 502, 503, 504})
MAX_WAIT_S = 30.0


class BudgetExceededError(Exception):
    """The allowance is used up; nothing was sent."""


class RedirectRefusedError(Exception):
    """The endpoint tried to send the request, and its credential, somewhere else."""


class UntrustedHostError(Exception):
    """A request for a host other than the one that was validated."""


@dataclass(frozen=True)
class Usage:
    attempts: int = 0  # requests actually sent
    responses: int = 0  # 2xx answers: the evidence that a model took part
    failed: int = 0  # attempts that did not get a 2xx answer
    retries: int = 0  # attempts that repeated a failed one
    gave_up: int = 0  # requests that ended without a 2xx answer after any retries
    denied: int = 0  # refused by the allowance before being sent

    def __sub__(self, other: Usage) -> Usage:
        return Usage(*(getattr(self, f.name) - getattr(other, f.name) for f in fields(self)))


class CallBudget:
    def __init__(self, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("the model-call limit must be a positive integer")
        self.limit = limit
        self._lock = threading.Lock()
        self._usage = Usage()

    def usage(self) -> Usage:
        with self._lock:
            return self._usage

    @property
    def remaining(self) -> int:
        return self.limit - self.usage().attempts

    def count(self, **delta: int) -> None:
        with self._lock:
            current = {f.name: getattr(self._usage, f.name) for f in fields(Usage)}
            self._usage = Usage(**{k: v + delta.get(k, 0) for k, v in current.items()})

    def reserve(self, *, retry: bool = False) -> None:
        with self._lock:
            u = self._usage
            current = {f.name: getattr(u, f.name) for f in fields(Usage)}
            if u.attempts >= self.limit:
                self._usage = Usage(**{**current, "denied": u.denied + 1})
                raise BudgetExceededError(f"model-call budget of {self.limit} is used up")
            self._usage = Usage(**{**current, "attempts": u.attempts + 1, "retries": u.retries + retry})


class BudgetedTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Reserve, pace, send; retry only transient failures of a model request.

    Retrying here cannot repeat a meal write: it resends a request *for* a completion, before any tool it might ask for
    has run."""

    def __init__(
        self,
        budget: CallBudget,
        *,
        host: str,
        inner: Any = None,
        max_retries: int = 2,
        min_interval_s: float = 0.0,
        backoff_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        asleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.budget, self.host = budget, host
        self.inner = inner
        self.max_retries, self.min_interval_s, self.backoff_s = max_retries, min_interval_s, backoff_s
        self._clock, self._sleep, self._asleep = clock, sleep, asleep
        self._sync: Any = None
        self._async: Any = None
        self._pace = threading.Lock()
        self._next_at = 0.0

    def _wait_for_slot(self) -> float:
        with self._pace:
            now = self._clock()
            wait = max(0.0, self._next_at - now)
            self._next_at = now + wait + self.min_interval_s
            return wait

    def _check_host(self, request: Any) -> None:
        if request.url.host != self.host:
            raise UntrustedHostError(f"refusing to send to {request.url.host!r}")

    def _delay(self, attempt: int, response: Any = None) -> float:
        header = response.headers.get("retry-after") if response is not None else None
        try:
            wanted = float(header) if header else self.backoff_s * 2**attempt
        except ValueError:
            wanted = self.backoff_s * 2**attempt
        return min(MAX_WAIT_S, max(0.0, wanted))

    def _classify(self, response: Any, attempt: int) -> bool:
        """Record the outcome. True: try again."""
        if 200 <= response.status_code < 300:
            self.budget.count(responses=1)
            return False
        self.budget.count(failed=1)
        if response.status_code in TRANSIENT and attempt < self.max_retries and self.budget.remaining > 0:
            return True
        self.budget.count(gave_up=1)
        if 300 <= response.status_code < 400:
            raise RedirectRefusedError(f"the endpoint answered {response.status_code}; redirects are not followed")
        return False

    def _failed(self, attempt: int) -> bool:
        self.budget.count(failed=1)
        if attempt < self.max_retries and self.budget.remaining > 0:
            return True
        self.budget.count(gave_up=1)
        return False

    def handle_request(self, request: Any) -> Any:
        self._check_host(request)
        if self.inner is None and self._sync is None:
            self._sync = httpx.HTTPTransport()
        transport = self.inner or self._sync
        for attempt in range(self.max_retries + 1):
            self.budget.reserve(retry=attempt > 0)
            self._sleep(self._wait_for_slot())
            try:
                response = transport.handle_request(request)
            except httpx.TransportError:
                if not self._failed(attempt):
                    raise
                self._sleep(self._delay(attempt))
                continue
            if not self._classify(response, attempt):
                return response
            delay = self._delay(attempt, response)
            response.close()
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def handle_async_request(self, request: Any) -> Any:
        self._check_host(request)
        if self.inner is None and self._async is None:
            self._async = httpx.AsyncHTTPTransport()
        transport = self.inner or self._async
        for attempt in range(self.max_retries + 1):
            self.budget.reserve(retry=attempt > 0)
            await self._asleep(self._wait_for_slot())
            try:
                response = await transport.handle_async_request(request)
            except httpx.TransportError:
                if not self._failed(attempt):
                    raise
                await self._asleep(self._delay(attempt))
                continue
            if not self._classify(response, attempt):
                return response
            delay = self._delay(attempt, response)
            await response.aclose()
            await self._asleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def close(self) -> None:
        if self._sync:
            self._sync.close()

    async def aclose(self) -> None:
        if self._async:
            await self._async.aclose()
