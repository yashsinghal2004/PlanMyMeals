"""Latency benchmark for retrieval (the hot path of every food lookup). Reproducible: `python -m evals.bench_retrieval`.

Measures the lexical+fuzzy path always, and the dense path (NumPy matmul + LRU query cache) with a fixed-latency
stub embedder so the numbers isolate *our* code from model inference time (use --embedder local for real ONNX).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import numpy as np

from planmymeals.core.config import PACKAGE_DIR
from planmymeals.data.catalog import FoodCatalog
from planmymeals.mlops.confidence import ConfidenceModel
from planmymeals.retrieval.hybrid import HybridRetriever

QUERIES = [
    json.loads(line)["query"]
    for line in Path(__file__)
    .with_name("datasets")
    .joinpath("retrieval.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]


class StubEmbedder:
    """Deterministic 384-d vectors with a simulated 8 ms model call (typical CPU ONNX small-model latency)."""

    async def embed(self, texts):
        return [np.random.default_rng(abs(hash(t)) % 2**32).normal(size=384).tolist() for t in texts]

    async def embed_query(self, text):
        await asyncio.sleep(0.008)
        return np.random.default_rng(abs(hash(text)) % 2**32).normal(size=384).tolist()


async def timed(retriever: HybridRetriever, queries: list[str]) -> list[float]:
    out = []
    for q in queries:
        t = time.perf_counter()
        await retriever.search(q, k=6)
        out.append((time.perf_counter() - t) * 1000)
    return out


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p))


async def main(embedder: str) -> None:
    catalog = FoodCatalog.from_csv(PACKAGE_DIR / "data" / "foods.csv")
    conf = ConfidenceModel.load()
    rows = []
    for label, emb in (("lexical+fuzzy", None), ("hybrid + dense (stub 8ms embed)", StubEmbedder())):
        if embedder == "local" and emb is not None:
            from planmymeals.llm.local_embedder import FastEmbedEmbedder

            emb = FastEmbedEmbedder()
            label = "hybrid + dense (local ONNX)"
        r = HybridRetriever(catalog, emb, conf)
        await r.build()
        cold = await timed(r, QUERIES)
        warm = await timed(r, QUERIES)  # same queries again: dense query vectors now come from the LRU cache
        rows.append((label, "cold", cold))
        rows.append((label, "warm cache", warm))
    print(f"| path | cache | p50 ms | p95 ms | p99 ms |  (n={len(QUERIES)} queries, {len(catalog)} foods)")
    print("|---|---|---|---|---|")
    for label, cache, xs in rows:
        print(f"| {label} | {cache} | {statistics.median(xs):.2f} | {pct(xs, 95):.2f} | {pct(xs, 99):.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["stub", "local"], default="stub")
    asyncio.run(main(ap.parse_args().embedder))
