"""Who is calling? Identity comes from a verified JWT, never from a tool argument."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from mcp.server.auth.provider import AccessToken
from redis.asyncio import Redis
from redis.exceptions import RedisError

from planmymeals.container import Container
from planmymeals.core.security import InvalidTokenError, decode_access_token
from planmymeals.db.repositories import UserRepo
from planmymeals.services.tokens import is_api_token

log = logging.getLogger(__name__)


class AuthenticationError(Exception):
    """Token missing, malformed, expired, forged, or belongs to a deleted account."""


async def verify_bearer(container: Container, token: str) -> str:
    """Return the user id for a valid credential.

    Two kinds are accepted: long-lived revocable API tokens (`pmm_...`, DB-checked) and the login JWT that the
    REST API issues (same rules as `api/deps.py`)."""
    if is_api_token(token):
        user_id = await container.tokens.verify(token)
        if user_id is None:
            raise AuthenticationError("invalid, expired or revoked API token")
        return user_id
    try:
        user_id = decode_access_token(token, container.settings.resolved_jwt_secret)
    except InvalidTokenError as exc:
        raise AuthenticationError("invalid or expired token") from exc
    async with container.sessionmaker() as session:
        if await UserRepo(session).get(user_id) is None:  # tokens of deleted accounts die immediately
            raise AuthenticationError("unknown account")
    return user_id


@dataclass
class JwtTokenVerifier:
    """`mcp.server.auth.provider.TokenVerifier` for the streamable-HTTP transport (resource-server role)."""

    container: Container

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            user_id = await verify_bearer(self.container, token)
        except AuthenticationError:
            return None
        # `subject` carries the user id; scopes are coarse: every user may use every tool, on their own data only.
        return AccessToken(token=token, client_id="planmymeals", subject=user_id, scopes=["meals"], expires_at=None)


class RateLimiter(Protocol):
    async def allow(self, user_id: str) -> bool: ...


class InMemoryRateLimiter:
    """Sliding-window limiter per user. Per-process: use `RedisRateLimiter` when running several replicas."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_minute, self.clock = per_minute, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def allow(self, user_id: str) -> bool:
        now, hits = self.clock(), self._hits[user_id]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return False
        hits.append(now)
        return True


class RedisRateLimiter:
    """Fixed-window counter shared by every replica (INCR + EXPIRE in one transaction, so it is atomic).

    Fails *open* if Redis is unreachable: a cache outage must not take the product down. Auth still applies."""

    def __init__(self, client: Redis, per_minute: int, clock: Callable[[], float] = time.time) -> None:
        self.client, self.per_minute, self.clock = client, per_minute, clock

    async def allow(self, user_id: str) -> bool:
        key = f"pmm:rl:{user_id}:{int(self.clock() // 60)}"
        try:
            async with self.client.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, 120)
                count, _ = await pipe.execute()
        except RedisError:
            log.warning("rate limiter unavailable; allowing request", exc_info=True)
            return True
        return int(count) <= self.per_minute


def build_rate_limiter(container: Container) -> RateLimiter:
    per_minute = container.settings.mcp_rate_limit_per_minute
    if container.redis is not None:
        return RedisRateLimiter(container.redis, per_minute)
    return InMemoryRateLimiter(per_minute)
