"""Redis-backed fixed-window rate limiter shared by every replica (REST API and MCP server)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)


class RedisRateLimiter:
    """INCR + EXPIRE in one transaction, so the count is atomic across replicas.

    Fails *open* if Redis is unreachable: a cache outage must not take the product down. Auth still applies."""

    def __init__(
        self, client: Redis, per_minute: int, clock: Callable[[], float] = time.time, prefix: str = "pmm:rl"
    ) -> None:
        self.client, self.per_minute, self.clock, self.prefix = client, per_minute, clock, prefix

    async def allow(self, key: str) -> bool:
        window_key = f"{self.prefix}:{key}:{int(self.clock() // 60)}"
        try:
            async with self.client.pipeline(transaction=True) as pipe:
                pipe.incr(window_key)
                pipe.expire(window_key, 120)
                count, _ = await pipe.execute()
        except RedisError:
            log.warning("rate limiter unavailable; allowing request", exc_info=True)
            return True
        return int(count) <= self.per_minute
