import asyncio
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient

from planmymeals.api.app import create_app
from planmymeals.core.metrics import Metrics
from planmymeals.core.ratelimit import RedisRateLimiter
from planmymeals.data.contract import validate
from planmymeals.db.session import create_engine, create_sessionmaker, init_db
from planmymeals.monitoring.drift import Baseline
from planmymeals.monitoring.store import Monitor
from planmymeals.retrieval.hybrid import HybridRetriever

BACKEND = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ /metrics
def test_metrics_endpoint_exposes_red_and_quality_signals(auth_client):
    auth_client.get("/api/v1/profile")
    res = auth_client.post("/api/v1/chat/stream", json={"message": "I ate 2 rotis for lunch"})
    assert res.status_code == 200
    body = auth_client.get("/metrics").text
    assert "pmm_http_requests_total" in body and 'route="/api/v1/profile"' in body  # route template, bounded labels
    assert "pmm_http_request_duration_seconds_bucket" in body
    assert "pmm_retrieval_outcomes_total" in body  # a food lookup happened
    assert 'pmm_model_info{model="retrieval-confidence"' in body
    assert "a@example.com" not in body and "user_id" not in body  # no per-user labels or PII in metrics


def test_metrics_requires_token_when_configured(settings):
    s = settings.model_copy(update={"metrics_token": "scrape-secret"})
    with TestClient(create_app(s)) as c:
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"Authorization": "Bearer scrape-secret"}).status_code == 200


# ------------------------------------------------------------------ monitor + drift (real DB)
@pytest.fixture
async def monitor(tmp_path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'm.db'}")
    await init_db(engine)
    base = Baseline("t", retrieval_fuzzy=[95.0] * 300, retrieval_status=["resolved"] * 300, intent=["log_meal"] * 300)
    yield Monitor(create_sessionmaker(engine), Metrics(), base, min_events=50)
    await engine.dispose()


async def test_monitor_flags_drift_and_exports_gauges(monitor):
    for _ in range(120):  # production suddenly sees weak matches that need clarification, and new intents
        monitor.record_retrieval("ambiguous", 62.0, 0.2)
        monitor.record_intent("out_of_scope")
    report = await monitor.report()
    assert report is not None and report.should_retrain
    assert {"retrieval_fuzzy", "retrieval_status", "intent"} <= set(report.alerting)
    text = monitor.metrics.render().decode()
    assert 'pmm_drift_alert{signal="retrieval_fuzzy"} 1.0' in text


async def test_monitor_quiet_when_distribution_matches_and_stores_no_text(monitor):
    for _ in range(120):
        monitor.record_retrieval("resolved", 95.0, 0.99)
        monitor.record_intent("log_meal")
    report = await monitor.report()
    assert not report.should_retrain
    assert await monitor.prune(keep_days=30) == 0
    rows = monitor._buffer  # flushed: nothing pending
    assert rows == []


async def test_monitor_disabled_records_nothing(monitor):
    monitor.enabled = False
    monitor.record_intent("help")
    assert monitor._buffer == []


async def test_safety_intent_counts_as_guardrail_event(monitor):
    monitor.record_intent("safety:crisis")
    assert 'pmm_guardrail_events_total{kind="crisis"} 1.0' in monitor.metrics.render().decode()


# ------------------------------------------------------------------ retrieval: numpy dense path + cache + confidence
class _Counting:
    def __init__(self, catalog):
        self.queries = 0
        self.dim = 8
        self.vecs = {
            f.name + "; " + ", ".join(f.aliases): np.random.default_rng(i).normal(size=8).tolist()
            for i, f in enumerate(catalog)
        }

    async def embed(self, texts):
        return [self.vecs.get(t, np.ones(8).tolist()) for t in texts]

    async def embed_query(self, text):
        self.queries += 1
        return np.ones(8).tolist()


async def test_query_embeddings_are_cached_and_dense_signal_used(catalog):
    emb = _Counting(catalog)
    r = HybridRetriever(catalog, emb, query_cache_size=2)
    await r.build()
    assert r._vectors is not None and np.allclose(np.linalg.norm(r._vectors, axis=1), 1.0, atol=1e-5)
    for _ in range(3):
        await r.search("roti")
    assert emb.queries == 1  # same text served from the cache
    await r.search("dosa")
    await r.search("idli")
    await r.search("roti")  # evicted by the size-2 LRU -> recomputed
    assert emb.queries == 4


async def test_hits_carry_calibrated_confidence(catalog):
    from planmymeals.mlops.confidence import ConfidenceModel

    r = HybridRetriever(catalog, confidence_model=ConfidenceModel.load())
    exact = await r.search("chapati", k=4)
    vague = await r.search("rice", k=4)
    assert exact[0].food.name == "Plain Roti" and exact[0].confidence > 0.9
    assert vague and vague[0].confidence < exact[0].confidence  # a generic query is less certain than an alias match
    assert all(0 <= h.confidence <= 1 for h in exact + vague)


# ------------------------------------------------------------------ redis rate limiter shared across replicas
async def test_redis_limiter_is_shared_between_instances_and_fails_open():
    redis = FakeAsyncRedis()
    a, b = RedisRateLimiter(redis, 3, prefix="t"), RedisRateLimiter(redis, 3, prefix="t")  # two "replicas"
    results = [await a.allow("ip"), await b.allow("ip"), await a.allow("ip"), await b.allow("ip")]
    assert results == [True, True, True, False]

    class Broken:
        def pipeline(self, **_):
            from redis.exceptions import ConnectionError as RedisConnError

            raise RedisConnError("down")

    assert await RedisRateLimiter(Broken(), 1).allow("x") is True  # outage must not take the API down


# ------------------------------------------------------------------ migrations + data contract
def test_alembic_upgrade_matches_models_and_downgrades(tmp_path):
    env = {**os.environ, "PMM_DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path / 'mig.db'}"}

    def alembic(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(  # noqa: S603
            [sys.executable, "-m", "alembic", *args], cwd=BACKEND, env=env, capture_output=True, text=True, check=False
        )

    for step in (["upgrade", "head"], ["check"], ["downgrade", "0001"], ["upgrade", "head"]):
        res = alembic(*step)
        assert res.returncode == 0, f"alembic {' '.join(step)} failed:\n{res.stdout}\n{res.stderr}"


def test_food_catalogue_satisfies_data_contract():
    from planmymeals.core.config import PACKAGE_DIR

    rep = validate(PACKAGE_DIR / "data" / "foods.csv")
    assert rep.ok, rep.errors


def test_data_contract_catches_bad_rows(tmp_path):
    from planmymeals.core.config import PACKAGE_DIR

    lines = (PACKAGE_DIR / "data" / "foods.csv").read_text(encoding="utf-8").splitlines()
    bad = lines[:2] + [
        "f001,Dup,dup,grain,indian,1,40,-5,3.5,20,3,vegan,dairy,lunch",  # duplicate id, negative kcal, vegan+dairy
        "f900,Odd,roti,grain,indian,1,40,100,500,20,3,vegan,,lunch",  # alias collides, protein out of bounds
    ]
    p = tmp_path / "bad.csv"
    p.write_text("\n".join(bad), encoding="utf-8")
    errors = " | ".join(validate(p).errors)
    for needle in (
        "duplicate id",
        "calories=-5",
        "vegan food lists animal allergen",
        "protein_g=500",
        "claimed by several",
    ):
        assert needle in errors


def test_alembic_adopts_a_database_created_by_create_all(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}"

    async def legacy_create() -> None:
        engine = create_engine(url)
        await init_db(engine)  # the pre-Alembic way of making tables
        await engine.dispose()

    asyncio.run(legacy_create())
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=BACKEND,
        env={**os.environ, "PMM_DATABASE_URL": url},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
