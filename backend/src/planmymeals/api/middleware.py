from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from planmymeals.core.logging import request_id_var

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
    """In-memory per-key limiter. Single-process only; swap for Redis when horizontally scaled."""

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
    def __init__(self, app, general_limit: int, auth_limit: int = 10) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.general = SlidingWindowLimiter(general_limit)
        self.auth = SlidingWindowLimiter(auth_limit)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        start = time.perf_counter()
        client = request.client.host if request.client else "unknown"
        path = request.url.path
        try:
            if path.startswith("/api/") and not self.general.allow(client):
                return self._limited(rid)
            if path.startswith("/api/v1/auth/") and not self.auth.allow(client):
                return self._limited(rid)
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"path": path})
            response = JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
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
