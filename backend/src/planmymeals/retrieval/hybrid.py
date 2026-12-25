"""Hybrid food retrieval: BM25 (lexical) + fuzzy (typo tolerant) + optional dense embeddings,
fused with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
import math
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from rapidfuzz import fuzz

from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import FoodItem
from planmymeals.mlops.confidence import ConfidenceModel
from planmymeals.retrieval.text import canonical, tokenize

log = logging.getLogger(__name__)

RRF_K = 60
STRICT_MIN = 75
TRUST_COVERAGE = 0.75
TRUST_STRICT = 80


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class SearchHit:
    food: FoodItem
    score: float  # fused score (higher is better)
    fuzzy: float  # best fuzzy match of the query against any name/alias, 0-100
    coverage: float = 0.0  # share of query tokens present in the best-matching name/alias
    strict: float = 0.0  # whole-string similarity (typo evidence), 0-100
    confidence: float | None = None  # calibrated P(this is the intended food); None if no model is loaded


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = docs
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg_len = sum(self.lens) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tfs, self.lens, strict=True):
            s = 0.0
            for term in query:
                if term not in tf:
                    continue
                f = tf[term]
                norm = f + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                s += self.idf[term] * f * (self.k1 + 1) / norm
            out.append(s)
        return out


def _cosine_matrix(query: Sequence[float], matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against every row (vectorised; rows pre-normalised at build time)."""
    q = np.asarray(query, dtype=np.float32)
    norm = np.linalg.norm(q)
    return matrix @ (q / norm) if norm else np.zeros(len(matrix), dtype=np.float32)


def _rank(scores: Sequence[float]) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return {idx: rank for rank, idx in enumerate(order) if scores[idx] > 0}


class HybridRetriever:
    def __init__(
        self,
        catalog: FoodCatalog,
        embedder: Embedder | None = None,
        confidence_model: ConfidenceModel | None = None,
        query_cache_size: int = 512,
    ) -> None:
        self.catalog = catalog
        self.embedder = embedder
        self.confidence_model = confidence_model
        # Query embeddings are a pure function of (model, text): safe to cache. Nothing user-specific is cached.
        self._qcache: OrderedDict[str, list[float]] = OrderedDict()
        self._qcache_size = query_cache_size
        self.query_vectors: list[list[float]] = []  # bounded in-memory sample for embedding-drift (never persisted)
        self._foods = catalog.all()
        self._canon_names = [[canonical(n) for n in f.names] for f in self._foods]
        self._name_tokens = [[set(tokenize(n)) for n in f.names] for f in self._foods]
        self._bm25 = BM25([tokenize(" ".join(f.names)) for f in self._foods])
        self._vectors: np.ndarray | None = None

    async def build(self) -> None:
        """Pre-compute dense vectors. Failure degrades gracefully to lexical-only search."""
        if not self.embedder:
            return
        try:
            raw = np.asarray(
                await self.embedder.embed([f"{f.name}; {', '.join(f.aliases)}" for f in self._foods]), dtype=np.float32
            )
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            self._vectors = raw / np.where(norms == 0, 1, norms)  # unit rows: cosine == dot product
            log.info("dense index built", extra={"foods": len(self._foods)})
        except Exception:  # noqa: BLE001 - any provider failure must not break startup
            log.warning("embedding index unavailable; using lexical search only", exc_info=True)
            self._vectors = None

    def _coverage(self, q_tokens: list[str], idx: int) -> float:
        q = set(q_tokens)
        return max((len(q & toks) / len(q) for toks in self._name_tokens[idx]), default=0.0)

    def _strict_scores(self, query: str) -> list[float]:
        """Whole-string similarity (no partial matching): separates real typos from coincidences."""
        q = canonical(query)
        return [max((fuzz.ratio(q, name) for name in names if name), default=0.0) for names in self._canon_names]

    def _fuzzy_scores(self, query: str) -> list[float]:
        q = canonical(query)
        return [max((fuzz.WRatio(q, name) for name in names if name), default=0.0) for names in self._canon_names]

    async def search(
        self,
        query: str,
        k: int = 5,
        *,
        allowed: Sequence[FoodItem] | None = None,
        use_bm25: bool = True,
        use_fuzzy: bool = True,
        use_dense: bool = True,
    ) -> list[SearchHit]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        bm25 = self._bm25.scores(q_tokens) if use_bm25 else [0.0] * len(self._foods)
        fuzzy = self._fuzzy_scores(query)
        fuzzy_for_rank = fuzzy if use_fuzzy else [0.0] * len(self._foods)

        rankings = [_rank(bm25), _rank([s if s >= 60 else 0 for s in fuzzy_for_rank])]
        if use_dense and self.embedder and self._vectors is not None:
            try:
                # Asymmetric models (e.g. Snowflake Arctic) need a query-side prefix; fall back to embed() otherwise.
                qv = await self._embed_query(query)
                rankings.append(_rank(_cosine_matrix(qv, self._vectors).tolist()))
            except Exception:  # noqa: BLE001
                log.warning("query embedding failed; skipping dense signal", exc_info=True)

        fused: dict[int, float] = {}
        for ranking in rankings:
            for idx, rank in ranking.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank)

        allowed_ids = {f.id for f in allowed} if allowed is not None else None
        strict = self._strict_scores(query)
        # A candidate needs lexical evidence (a shared token) or strict string similarity (a real typo);
        # partial-match coincidences such as "ramen" ~ "Rasam" are not evidence.
        eligible = {i for i in range(len(self._foods)) if bm25[i] > 0 or strict[i] >= STRICT_MIN}
        hits = [
            SearchHit(self._foods[i], score, fuzzy[i], self._coverage(q_tokens, i), strict[i])
            for i, score in fused.items()
            if i in eligible and (allowed_ids is None or self._foods[i].id in allowed_ids)
        ]
        # Fused score first; fuzzy quality breaks ties so an exact alias outranks partial overlaps.
        hits.sort(key=lambda h: (h.score, h.fuzzy), reverse=True)
        hits = hits[:k]
        if self.confidence_model and hits:
            hits = [replace(h, confidence=c) for h, c in zip(hits, self.confidence_model.score_hits(hits), strict=True)]
        return hits

    async def _embed_query(self, query: str) -> list[float]:
        key = canonical(query)
        if key in self._qcache:
            self._qcache.move_to_end(key)
            return self._qcache[key]
        assert self.embedder is not None
        embed_query = getattr(self.embedder, "embed_query", None)
        qv = await embed_query(query) if embed_query else (await self.embedder.embed([query]))[0]
        self._qcache[key] = qv
        if len(self._qcache) > self._qcache_size:
            self._qcache.popitem(last=False)
        self.query_vectors.append(qv)
        del self.query_vectors[:-500]
        return qv


@dataclass(frozen=True)
class Resolution:
    status: str  # "resolved" | "ambiguous" | "not_found"
    hits: list[SearchHit]

    @property
    def best(self) -> SearchHit | None:
        return self.hits[0] if self.hits else None


def resolve(hits: list[SearchHit], max_options: int = 3) -> Resolution:
    """Decide whether a query maps to one food, needs a clarifying question, or has no match."""
    if not hits:
        return Resolution("not_found", [])
    ranked = sorted(hits, key=lambda h: h.fuzzy, reverse=True)
    top = ranked[0]
    runner_up = ranked[1].fuzzy if len(ranked) > 1 else 0.0
    # Never auto-resolve on a lone shared token ("ice cream" ~ "full cream milk"): require that most of
    # the query is covered by the match, or that it is a convincing whole-string typo.
    trusted = top.coverage >= TRUST_COVERAGE or top.strict >= TRUST_STRICT
    if trusted and top.fuzzy >= 95 and runner_up <= top.fuzzy - 5:
        return Resolution("resolved", [top])
    if trusted and top.fuzzy >= 85 and runner_up < top.fuzzy - 10:
        return Resolution("resolved", [top])
    options = [h for h in ranked if h.fuzzy >= 60][:max_options]
    if not options:
        return Resolution("not_found", [])
    return Resolution("ambiguous", options)
