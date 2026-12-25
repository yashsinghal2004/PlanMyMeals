from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from planmymeals.core.logging import request_id_var
from planmymeals.core.ratelimit import RedisRateLimiter

log = logging.getLogger("planmymeals.access")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
    ),
}


class SlidingWindowLimiter:
    """In-memory per-key limiter (fallback when no Redis is configured; single-process only)."""

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit, self.window = limit, window_s
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request IDs, rate limiting (Redis when configured, so limits hold across replicas), RED metrics, access log."""

    def __init__(self, app, general_limit: int, auth_limit: int = 10) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.general = SlidingWindowLimiter(general_limit)
        self.auth = SlidingWindowLimiter(auth_limit)
        self.general_limit, self.auth_limit = general_limit, auth_limit
        self._redis_limiters: dict[int, tuple[RedisRateLimiter, RedisRateLimiter]] = {}

    async def _allowed(self, request: Request, kind: str, client: str) -> bool:
        container = getattr(request.app.state, "container", None)
        redis = getattr(container, "redis", None)
        if redis is None:
            return (self.general if kind == "general" else self.auth).allow(client)
        pair = self._redis_limiters.get(id(redis))
        if pair is None:
            pair = self._redis_limiters[id(redis)] = (
                RedisRateLimiter(redis, self.general_limit, prefix="pmm:rl:api"),
                RedisRateLimiter(redis, self.auth_limit, prefix="pmm:rl:auth"),
            )
        return await (pair[0] if kind == "general" else pair[1]).allow(client)

    @staticmethod
    def _observe(request: Request, status_code: int, seconds: float) -> None:
        container = getattr(request.app.state, "container", None)
        if container is None or request.url.path in ("/metrics", "/health", "/ready"):
            return
        route = getattr(request.scope.get("route"), "path", None) or "unmatched"  # template, not raw path: bounded
        container.metrics.http_requests.labels(request.method, route, str(status_code)).inc()
        container.metrics.http_latency.labels(request.method, route).observe(seconds)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        start = time.perf_counter()
        client = request.client.host if request.client else "unknown"
        path = request.url.path
        try:
            if path.startswith("/api/") and not await self._allowed(request, "general", client):
                return self._limited(rid)
            if path.startswith("/api/v1/auth/") and not await self._allowed(request, "auth", client):
                return self._limited(rid)
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"path": path})
            response = JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
        self._observe(request, response.status_code, time.perf_counter() - start)
        response.headers["X-Request-ID"] = rid
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        log.info(
            "request",
            extra={
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            },
        )
        request_id_var.reset(token)
        return response

    @staticmethod
    def _limited(rid: str) -> Response:
        return JSONResponse(
            {"detail": "Too many requests", "request_id": rid}, status_code=429, headers={"Retry-After": "60"}
        )
