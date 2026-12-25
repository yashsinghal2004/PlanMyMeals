"""Request-level micro-batching for embedding calls.

Why: an embedding model call has a large fixed cost (a network round trip for hosted models, a forward-pass setup
for local ones) and a small per-item cost. When several requests need a query embedding at the same moment, one call
with N items is far cheaper than N calls with one item each. Rate limits (hosted) and CPU contention (local) are the
real constraint under concurrency, not single-request latency.

Trade-off: the first request in a window waits up to `window_s` for company. That is a pure loss when traffic is
sparse, so the batcher is OFF by default (`PMM_EMBEDDING_BATCH_WINDOW_MS=0`); enable it when concurrent query-embedding
cache misses are common. A batch is flushed early as soon as `max_batch` items are waiting.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class MicroBatcher(Generic[T, R]):
    """Coalesce concurrent `submit(item)` calls into one `fn(list_of_items)` call.

    `fn` must return one result per input, in order. If `fn` raises, every waiting caller receives that exception
    (callers own their fallback, exactly as they would for an unbatched call). A caller that is cancelled while
    waiting is dropped without affecting the rest of its batch.
    """

    def __init__(
        self, fn: Callable[[list[T]], Awaitable[Sequence[R]]], *, window_s: float, max_batch: int = 32
    ) -> None:
        if window_s <= 0 or max_batch < 1:
            raise ValueError("window_s must be > 0 and max_batch >= 1")
        self._fn = fn
        self._window_s = window_s
        self._max_batch = max_batch
        self._pending: list[tuple[T, asyncio.Future[R]]] = []
        self._timer: asyncio.Task[None] | None = None
        self.batches_flushed = 0
        self.items_flushed = 0

    async def submit(self, item: T) -> R:
        fut: asyncio.Future[R] = asyncio.get_running_loop().create_future()
        self._pending.append((item, fut))
        if len(self._pending) >= self._max_batch:
            self._flush_now()
        elif self._timer is None:
            self._timer = asyncio.create_task(self._flush_after_window())
        return await fut

    async def _flush_after_window(self) -> None:
        await asyncio.sleep(self._window_s)
        self._timer = None
        self._flush_now()

    def _flush_now(self) -> None:
        if self._timer is not None and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None
        batch, self._pending = self._pending, []
        live = [(item, fut) for item, fut in batch if not fut.cancelled()]
        if live:
            task = asyncio.create_task(self._run(live))
            task.add_done_callback(lambda _t: None)  # exceptions are delivered to the futures, never lost

    async def _run(self, batch: list[tuple[T, asyncio.Future[R]]]) -> None:
        self.batches_flushed += 1
        self.items_flushed += len(batch)
        try:
            results = await self._fn([item for item, _ in batch])
            if len(results) != len(batch):
                raise RuntimeError(f"batch function returned {len(results)} results for {len(batch)} inputs")
        except Exception as exc:  # noqa: BLE001 - delivered to every waiter, who own their fallback
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(exc)
            return
        for (_, fut), result in zip(batch, results, strict=True):
            if not fut.done():
                fut.set_result(result)


class BatchingEmbedder:
    """Wrap an embedder so concurrent *query* embeddings share one model call. Passage/catalogue embedding is
    already one big batch at startup and passes straight through.

    The inner embedder may expose `embed_queries(list[str])` (preferred: keeps asymmetric query prefixes); otherwise
    `embed()` is used. Identical queries inside one window are embedded once.
    """

    def __init__(self, inner: Any, *, window_s: float, max_batch: int = 32) -> None:
        self.inner = inner
        self.model = getattr(inner, "model", "unknown")
        self._batcher: MicroBatcher[str, list[float]] = MicroBatcher(
            self._embed_unique, window_s=window_s, max_batch=max_batch
        )

    async def _embed_unique(self, texts: list[str]) -> list[list[float]]:
        unique = list(dict.fromkeys(texts))
        fn = getattr(self.inner, "embed_queries", None) or self.inner.embed
        vectors = dict(zip(unique, await fn(unique), strict=True))
        return [vectors[t] for t in texts]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.inner.embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._batcher.submit(text)

    @property
    def stats(self) -> dict[str, int]:
        return {"batches": self._batcher.batches_flushed, "items": self._batcher.items_flushed}
