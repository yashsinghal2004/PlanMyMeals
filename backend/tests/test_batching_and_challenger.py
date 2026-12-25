import asyncio

import numpy as np
import pytest

from planmymeals.core.config import Settings
from planmymeals.llm.batching import BatchingEmbedder, MicroBatcher
from planmymeals.llm.factory import build_embedder


class CountingEmbedder:
    """Stands in for a model with a fixed per-call cost: counts calls and the items each call carried."""

    model = "stub"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_queries(self, texts):
        self.calls.append(list(texts))
        await asyncio.sleep(0.005)
        return [[float(len(t)), 1.0] for t in texts]

    async def embed(self, texts):
        return [[float(len(t)), 0.0] for t in texts]


async def test_concurrent_queries_share_one_model_call_and_get_their_own_vectors():
    inner = CountingEmbedder()
    emb = BatchingEmbedder(inner, window_s=0.02)
    words = ["dal", "paneer", "roti", "idli", "dal"]
    vectors = await asyncio.gather(*(emb.embed_query(w) for w in words))
    assert [v[0] for v in vectors] == [len(w) for w in words]  # ordering preserved per caller
    assert len(inner.calls) == 1
    assert inner.calls[0] == ["dal", "paneer", "roti", "idli"]  # duplicate embedded once
    assert emb.stats == {"batches": 1, "items": 5}


async def test_full_batch_flushes_immediately_without_waiting_for_the_window():
    inner = CountingEmbedder()
    emb = BatchingEmbedder(inner, window_s=5.0, max_batch=3)  # a 5 s window would time the test out
    out = await asyncio.wait_for(asyncio.gather(*(emb.embed_query(w) for w in ("a", "bb", "ccc"))), timeout=1)
    assert [v[0] for v in out] == [1, 2, 3]


async def test_sequential_requests_are_separate_batches():
    inner = CountingEmbedder()
    emb = BatchingEmbedder(inner, window_s=0.005)
    await emb.embed_query("a")
    await emb.embed_query("b")
    assert len(inner.calls) == 2


async def test_provider_failure_reaches_every_waiter_and_the_batcher_recovers():
    state = {"fail": True}

    async def fn(items):
        if state["fail"]:
            raise ConnectionError("down")
        return [i * 2 for i in items]

    b: MicroBatcher[int, int] = MicroBatcher(fn, window_s=0.01)
    results = await asyncio.gather(b.submit(1), b.submit(2), return_exceptions=True)
    assert all(isinstance(r, ConnectionError) for r in results)
    state["fail"] = False
    assert await b.submit(4) == 8


async def test_cancelled_caller_does_not_break_its_batch():
    async def fn(items):
        return [i + 1 for i in items]

    b: MicroBatcher[int, int] = MicroBatcher(fn, window_s=0.02)
    doomed = asyncio.create_task(b.submit(1))
    keeper = asyncio.create_task(b.submit(10))
    await asyncio.sleep(0)
    doomed.cancel()
    assert await keeper == 11


async def test_wrong_result_count_is_an_error_not_silent_misalignment():
    async def fn(items):
        return items[:-1]

    b: MicroBatcher[int, int] = MicroBatcher(fn, window_s=0.005)
    with pytest.raises(RuntimeError, match="results for"):
        await asyncio.gather(b.submit(1), b.submit(2))


def test_batching_is_off_by_default_and_enabled_by_config():
    base = dict(use_embeddings=True, embedding_provider="local")
    assert not isinstance(build_embedder(Settings(**base)), BatchingEmbedder)
    assert isinstance(build_embedder(Settings(**base, embedding_batch_window_ms=5)), BatchingEmbedder)


# --------------------------------------------------------------- challenger + report (optional [ml] extra)
def test_reliability_table_matches_hand_computation():
    pytest.importorskip("pandas")
    from planmymeals.mlops.report import reliability_table

    t = reliability_table(np.array([1, 1, 0, 0]), np.array([0.9, 0.9, 0.1, 0.3]), bins=2)
    assert t["n"].tolist() == [2, 2]
    assert t["observed_rate"].tolist() == [0.0, 1.0]
    assert t["mean_predicted"].tolist() == [0.2, 0.9]


def test_challenger_is_deterministic_and_adoption_rule_is_enforced():
    pytest.importorskip("torch")
    from planmymeals.mlops import challenger
    from planmymeals.mlops.confidence import cross_val_predict

    rng = np.random.default_rng(1)
    x = rng.normal(size=(240, 3))
    g = np.repeat(np.arange(60), 4)
    y = x[:, 0] + 0.3 * rng.normal(size=240) > 0  # linearly separable-ish: nothing for an MLP to add
    oof = cross_val_predict(x, y, g, folds=4, seed=3)
    a = challenger.compare(x, y, g, oof, 4, 3)
    b = challenger.compare(x, y, g, oof, 4, 3)
    assert a.mlp == b.mlp  # same seed, same numbers
    assert not a.adopt  # no headroom over logistic regression, so it must not be adopted
