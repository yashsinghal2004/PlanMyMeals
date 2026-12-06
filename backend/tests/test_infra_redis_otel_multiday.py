"""Redis-backed rate limiting, OpenTelemetry instrumentation and multi-day planning."""

from __future__ import annotations

from contextlib import AsyncExitStack

import fakeredis
import pytest
from mcp import Client
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from redis.exceptions import ConnectionError as RedisConnectionError

from planmymeals.container import build_container
from planmymeals.core.config import Settings
from planmymeals.core.telemetry import Telemetry, configure_telemetry
from planmymeals.domain.models import Allergen, Diet
from planmymeals.mcp_server.identity import RedisRateLimiter, build_rate_limiter
from planmymeals.mcp_server.server import build_server
from planmymeals.services.planning import MAX_PLAN_DAYS

ADULT = {
    "age": 30,
    "sex": "female",
    "weight_kg": 70,
    "height_cm": 168,
    "activity_level": "moderate",
    "goal_type": "maintain",
}


async def register(container, email="a@example.com") -> str:
    await container.auth.register(email, "password123")
    from planmymeals.db.repositories import UserRepo

    async with container.sessionmaker() as s:
        return (await UserRepo(s).by_email(email)).id


# ------------------------------------------------------------------ Redis rate limiting
async def test_redis_limiter_is_shared_across_replicas():
    server = fakeredis.FakeServer()
    a = RedisRateLimiter(fakeredis.FakeAsyncRedis(server=server), per_minute=3, clock=lambda: 600.0)
    b = RedisRateLimiter(fakeredis.FakeAsyncRedis(server=server), per_minute=3, clock=lambda: 600.0)
    results = [await a.allow("u"), await b.allow("u"), await a.allow("u"), await b.allow("u")]
    assert results == [True, True, True, False]  # two "replicas" draw on one budget
    assert await b.allow("someone-else")


async def test_redis_limiter_window_rolls_over_and_keys_expire():
    client = fakeredis.FakeAsyncRedis()
    now = [600.0]
    rl = RedisRateLimiter(client, per_minute=1, clock=lambda: now[0])
    assert await rl.allow("u") and not await rl.allow("u")
    now[0] += 60
    assert await rl.allow("u")  # new minute, new counter
    keys = await client.keys("pmm:rl:*")
    assert keys
    for key in keys:
        assert 0 < await client.ttl(key) <= 120


async def test_redis_limiter_fails_open_when_redis_is_down():
    class Down:
        def pipeline(self, **_):
            raise RedisConnectionError("down")

    assert await RedisRateLimiter(Down(), per_minute=1).allow("u") is True


async def test_container_picks_redis_limiter_when_configured(settings):
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        from planmymeals.mcp_server.identity import InMemoryRateLimiter

        assert isinstance(build_rate_limiter(c), InMemoryRateLimiter)
        c.redis = fakeredis.FakeAsyncRedis()
        assert isinstance(build_rate_limiter(c), RedisRateLimiter)


async def test_mcp_tools_are_limited_through_redis(settings):
    settings.mcp_rate_limit_per_minute = 2
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        limiter = RedisRateLimiter(
            fakeredis.FakeAsyncRedis(), 2, clock=lambda: 600.0
        )  # fixed clock: no minute rollover
        uid = await register(c)
        async with Client(build_server(c, static_user_id=uid, rate_limiter=limiter)) as cl:
            assert not (await cl.call_tool("get_profile", {})).is_error
            assert not (await cl.call_tool("get_profile", {})).is_error
            third = await cl.call_tool("get_profile", {})
            assert third.is_error and "Rate limit" in third.content[0].text


# ------------------------------------------------------------------ OpenTelemetry
def _providers():
    spans, reader = InMemorySpanExporter(), InMemoryMetricReader()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(spans))
    return Telemetry(tp, MeterProvider(metric_readers=[reader])), spans, reader


def _points(reader, name):
    data = reader.get_metrics_data()
    out = []
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                if m.name == name:
                    out += list(m.data.data_points)
    return out


async def test_tool_calls_emit_spans_and_metrics_without_leaking_identity(settings):
    telemetry, spans, reader = _providers()
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        uid = await register(c)
        async with Client(build_server(c, static_user_id=uid, telemetry=telemetry)) as cl:
            await cl.call_tool("get_profile", {})
            await cl.call_tool("log_meal", {"items": [{"name": "I want to kill myself"}]})
            await cl.call_tool("log_food", {"food_id": "nope", "meal_type": "lunch"})

    by_name = {s.name: s for s in spans.get_finished_spans()}
    assert {"mcp.tool get_profile", "mcp.tool log_meal", "mcp.tool log_food"} <= set(by_name)
    assert by_name["mcp.tool get_profile"].attributes["pmm.outcome"] == "ok"
    assert by_name["mcp.tool log_meal"].attributes["pmm.outcome"] == "safety_refusal"
    assert by_name["mcp.tool log_food"].attributes["pmm.outcome"] == "refused"
    for span in by_name.values():  # privacy: only a pseudonymous hash, never the raw id or user text
        blob = str(dict(span.attributes))
        assert uid not in blob and "kill myself" not in blob

    counts = {(p.attributes["tool"], p.attributes["outcome"]): p.value for p in _points(reader, "pmm.tool.calls")}
    assert counts[("get_profile", "ok")] == 1 and counts[("log_meal", "safety_refusal")] == 1
    assert sum(p.value for p in _points(reader, "pmm.safety.refusals")) == 1
    assert all(p.count >= 1 for p in _points(reader, "pmm.tool.duration"))


async def test_internal_errors_are_recorded_as_error_spans(settings, monkeypatch):
    telemetry, spans, reader = _providers()
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        uid = await register(c)

        async def boom(*_a, **_k):
            raise RuntimeError("db exploded")

        monkeypatch.setattr(c.profiles, "get", boom)
        async with Client(build_server(c, static_user_id=uid, telemetry=telemetry)) as cl:
            res = await cl.call_tool("get_profile", {})
            assert res.is_error and "db exploded" not in res.content[0].text  # no internals leak
    (span,) = [s for s in spans.get_finished_spans() if s.name == "mcp.tool get_profile"]
    assert span.attributes["pmm.outcome"] == "error" and span.status.status_code.name == "ERROR"
    assert span.events and span.events[0].name == "exception"


def test_telemetry_is_a_noop_without_an_endpoint():
    assert configure_telemetry(Settings(_env_file=None, env="test")) is False


def test_telemetry_configures_exporters_when_endpoint_is_set(monkeypatch):
    from opentelemetry import metrics, trace

    installed = {}
    monkeypatch.setattr(trace, "set_tracer_provider", lambda p: installed.setdefault("tracer", p))
    monkeypatch.setattr(metrics, "set_meter_provider", lambda p: installed.setdefault("meter", p))
    settings = Settings(_env_file=None, env="test", otel_endpoint="http://collector:4318/")
    assert configure_telemetry(settings) is True
    resource = installed["tracer"].resource.attributes
    assert resource["service.name"] == "planmymeals" and resource["deployment.environment"] == "test"
    assert "meter" in installed


# ------------------------------------------------------------------ multi-day plans
def chat(c, message):
    res = c.post("/api/v1/chat", json={"message": message})
    assert res.status_code == 200, res.text
    return res.json()


@pytest.mark.parametrize(
    ("text", "days"),
    [("make me a 3 day meal plan", 3), ("seven day plan", 7), ("weekly meal plan", 7), ("meal plan", 1)],
)
def test_requested_days_parsing(text, days):
    from planmymeals.agents.offline_graph import requested_days

    assert requested_days(text) == days


def test_rest_multi_day_plan_is_varied_verified_and_persisted(auth_client, catalog):
    auth_client.put("/api/v1/profile", json=ADULT | {"diet": "vegetarian", "allergies": ["peanuts"]})
    res = auth_client.post("/api/v1/meal-plan?days=5")
    assert res.status_code == 200
    plans = res.json()["plans"]
    assert len(plans) == 5 and res.json()["plan"] == plans[0]
    menus = [tuple(sorted(i["food_id"] for m in p["meals"] for i in m["items"])) for p in plans]
    assert len(set(menus)) >= 4  # days differ
    for p in plans:
        assert abs(p["calorie_error_pct"]) <= 10
        for m in p["meals"]:
            for i in m["items"]:
                assert catalog.get(i["food_id"]).is_allowed(Diet.VEGETARIAN, {Allergen.PEANUTS})
    latest = auth_client.get("/api/v1/meal-plan/latest").json()
    assert latest["plans"] == plans and latest["plan"] == plans[0]  # round-trips, day 1 stays a plain plan
    assert auth_client.post("/api/v1/meal-plan?days=8").status_code == 422


def test_chat_builds_a_multi_day_plan_and_caps_at_the_maximum(auth_client):
    chat(auth_client, "I'm 28 years old, male, 80 kg, 178 cm, moderately active, want to lose weight")
    out = chat(auth_client, "give me a 3 day meal plan")
    assert len(out["data"]["plans"]) == 3 and "Day 3:" in out["reply"] and "Day 4:" not in out["reply"]
    capped = chat(auth_client, "make me a monthly meal plan")
    assert len(capped["data"]["plans"]) == MAX_PLAN_DAYS and "up to 7 days" in capped["reply"]
    single = chat(auth_client, "make me a meal plan")
    assert len(single["data"]["plans"]) == 1 and "Day 1:" not in single["reply"]


async def test_mcp_multi_day_plan_and_blocked_users_get_no_days(settings):
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        uid = await register(c)
        async with Client(build_server(c, static_user_id=uid)) as cl:
            await cl.call_tool("update_profile", ADULT)
            plan = (await cl.call_tool("generate_meal_plan", {"days": 4})).structured_content
            assert plan["status"] == "ok" and len(plan["plans"]) == 4 and plan["plan"] == plan["plans"][0]
            latest = (await cl.call_tool("get_latest_meal_plan", {})).structured_content
            assert len(latest["plans"]) == 4
            assert (await cl.call_tool("generate_meal_plan", {"days": 99})).is_error  # schema-bounded

            await cl.call_tool("update_profile", {"age": 15})
            blocked = (await cl.call_tool("generate_meal_plan", {"days": 7})).structured_content
            assert blocked["status"] == "blocked" and blocked["plans"] == []
