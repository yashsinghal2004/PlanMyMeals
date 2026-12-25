"""Local CPU embeddings via fastembed (ONNX runtime): no API key, no per-call network latency.

Default model is Snowflake Arctic Embed XS (22M params, 384-d) - small enough for a 2-core, low-RAM machine.
The model is downloaded once on first use, then served from the local cache.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any


class FastEmbedEmbedder:
    def __init__(self, model: str = "snowflake/snowflake-arctic-embed-xs") -> None:
        self.model = model
        self._engine: Any = None

    def _load(self) -> Any:
        if self._engine is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError("local embeddings need fastembed: pip install -e .[embeddings]") from exc
            self._engine = TextEmbedding(model_name=self.model)
        return self._engine

    def _passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._load().passage_embed(texts)]

    def _query(self, text: str) -> list[float]:
        return next(iter(self._load().query_embed([text]))).tolist()

    def _queries(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._load().query_embed(texts)]

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """One ONNX forward pass for several queries (used by the micro-batcher)."""
        return await asyncio.to_thread(self._queries, list(texts))

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._passages, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._query, text)
