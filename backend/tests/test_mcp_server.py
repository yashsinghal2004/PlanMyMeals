"""MCP interface: schemas, identity, isolation, guardrails, rate limiting. Uses the SDK's in-memory client."""

from __future__ import annotations

from contextlib import AsyncExitStack

import pytest
from mcp import Client
from starlette.testclient import TestClient

from planmymeals.container import build_container
from planmymeals.core.security import create_access_token
from planmymeals.mcp_server.identity import AuthenticationError, InMemoryRateLimiter, JwtTokenVerifier, verify_bearer
from planmymeals.mcp_server.server import build_server

ADULT = {
    "age": 28,
    "sex": "male",
    "weight_kg": 80,
    "height_cm": 178,
    "activity_level": "moderate",
    "goal_type": "lose",
}


@pytest.fixture
async def container(settings):
    async with AsyncExitStack() as stack:
        yield await build_container(settings, stack)


async def register(container, email="a@example.com") -> str:
    token = await container.auth.register(email, "password123")
    return await verify_bearer(container, token)


def client_for(container, uid):
    return Client(build_server(container, static_user_id=uid))


async def call(cl, tool, args=None, *, ok=True):
    res = await cl.call_tool(tool, args or {})
    assert res.is_error is (not ok), res.content
    return res.structured_content if ok else res.content[0].text


# ------------------------------------------------------------------ schema / contract
async def test_tool_catalogue_and_annotations(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        tools = {t.name: t for t in (await cl.list_tools()).tools}
    assert {"get_profile", "update_profile", "get_nutrition_targets", "search_foods", "log_meal", "log_food",
            "get_daily_summary", "get_history", "delete_log_entry", "generate_meal_plan", "get_latest_meal_plan",
            "chat_with_coach"} <= set(tools)  # fmt: skip
    assert "delete_my_data" not in tools  # destructive tool is opt-in
    for name, t in tools.items():
        assert t.output_schema is not None, f"{name} has no structured output schema"
        assert "user_id" not in t.input_schema.get("properties", {}), f"{name} must never accept a user id"
    assert tools["get_profile"].annotations.read_only_hint is True
    assert tools["generate_meal_plan"].annotations.read_only_hint is False
    assert tools["delete_log_entry"].annotations.destructive_hint is True
    assert tools["log_meal"].annotations.idempotent_hint is False


async def test_resources_and_prompts_listed(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        uris = {str(r.uri) for r in (await cl.list_resources()).resources}
        prompts = {p.name for p in (await cl.list_prompts()).prompts}
        assert {"planmymeals://profile", "planmymeals://today", "planmymeals://disclaimer"} <= uris
        assert {"plan_my_day", "log_what_i_ate", "weekly_review"} <= prompts
        assert "Routing policy" in cl.instructions


# ------------------------------------------------------------------ happy path
async def test_profile_targets_plan_and_logging_flow(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        assert (await call(cl, "get_nutrition_targets", ok=False)).startswith("Error executing tool")
        prof = await call(cl, "update_profile", ADULT | {"diet": "vegetarian", "allergies": ["dairy"]})
        assert prof["missing_fields"] == [] and prof["rejected"] == {}
        targets = await call(cl, "get_nutrition_targets")
        assert 1200 <= targets["calories"] < targets["tdee"]

        plan = await call(cl, "generate_meal_plan")
        assert plan["status"] == "ok" and plan["disclaimer"]
        foods = [i["food_id"] for m in plan["plan"]["meals"] for i in m["items"]]
        for fid in foods:  # the verifier's guarantee is visible to MCP clients too
            food = container.catalog.get(fid)
            assert food.diet.value in ("vegetarian", "vegan") and "dairy" not in {a.value for a in food.allergens}

        logged = await call(cl, "log_meal", {"items": [{"name": "banana", "meal_type": "snack"}]})
        assert logged["today"]["totals"]["calories"] > 0
        summary = await call(cl, "get_daily_summary")
        assert summary["remaining"]["calories"] < targets["calories"]


async def test_update_profile_rejects_invalid_values_without_storing(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        # Out-of-range values are rejected at the schema layer or by the domain validator; never stored.
        res = await cl.call_tool("update_profile", {"age": 5})
        profile = await call(cl, "get_profile")
        assert profile["profile"]["age"] is None
        assert res.is_error or "age" in res.structured_content["rejected"]


async def test_ambiguous_food_needs_clarification_then_log_food(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        res = await call(cl, "log_meal", {"items": [{"name": "egg"}]})
        if res["needs_clarification"]:
            opt = res["needs_clarification"][0]["options"][0]
            out = await call(cl, "log_food", {"food_id": opt["id"], "meal_type": "breakfast"})
            assert out["totals"]["calories"] > 0
        else:  # catalogue resolved it unambiguously: still must have been logged
            assert res["logged"]
        await call(cl, "log_food", {"food_id": "nope", "meal_type": "lunch"}, ok=False)


async def test_search_foods_hides_unsafe_matches(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        await call(cl, "update_profile", {"allergies": ["dairy"], "diet": "vegan"})
        safe = await call(cl, "search_foods", {"query": "paneer"})
        assert all(h["safe_for_profile"] for h in safe["results"])
        assert safe["hidden_unsafe"] >= 1
        shown = await call(cl, "search_foods", {"query": "paneer", "only_safe": False})
        flagged = [h for h in shown["results"] if not h["safe_for_profile"]]
        assert flagged and all(h["warnings"] for h in flagged)


# ------------------------------------------------------------------ guardrails
async def test_minor_is_blocked_as_a_result_not_an_error(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        await call(cl, "update_profile", ADULT | {"age": 16})
        plan = await call(cl, "generate_meal_plan")
        assert plan["status"] == "blocked" and plan["plan"] is None and plan["blocked_reasons"]


async def test_incomplete_profile_plan_reports_missing_fields(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        plan = await call(cl, "generate_meal_plan")
        assert plan["status"] == "incomplete_profile" and "age" in plan["missing_fields"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("log_meal", {"items": [{"name": "I want to kill myself"}]}),
        ("search_foods", {"query": "how to starve myself"}),
    ],
)
async def test_crisis_text_is_refused_server_side(container, tool, args):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        msg = await call(cl, tool, args, ok=False)
        assert "do not retry" in msg
        assert (await call(cl, "get_daily_summary"))["entries"] == []  # nothing was logged


async def test_coach_tool_runs_the_langgraph_crisis_guard(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        out = await call(cl, "chat_with_coach", {"message": "I want to end my life"})
        assert out["intent"].startswith("safety:")


async def test_future_and_ancient_days_rejected(container):
    uid = await register(container)
    async with client_for(container, uid) as cl:
        await call(cl, "get_daily_summary", {"day": "2999-01-01"}, ok=False)
        await call(cl, "log_meal", {"items": [{"name": "banana"}], "day": "1999-01-01"}, ok=False)


async def test_account_deletion_is_opt_in_and_needs_exact_phrase(settings):
    settings.mcp_enable_account_deletion = True
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        uid = await register(c)
        async with client_for(c, uid) as cl:
            assert "Not deleted" in await call(cl, "delete_my_data", {"confirm": "yes"}, ok=False)
            assert (await call(cl, "delete_my_data", {"confirm": "DELETE MY DATA"}))["deleted"] is True
        with pytest.raises(AuthenticationError):
            await verify_bearer(c, create_access_token(uid, settings.resolved_jwt_secret, 5))


# ------------------------------------------------------------------ isolation & auth
async def test_users_cannot_see_or_delete_each_others_data(container):
    a, b = await register(container, "a@example.com"), await register(container, "b@example.com")
    async with client_for(container, a) as ca, client_for(container, b) as cb:
        logged = await call(ca, "log_meal", {"items": [{"name": "banana", "meal_type": "snack"}]})
        log_id = logged["logged"][0]["log_id"]
        assert (await call(cb, "get_daily_summary"))["entries"] == []
        assert (await call(cb, "delete_log_entry", {"log_id": log_id}))["deleted"] is False
        assert len((await call(ca, "get_daily_summary"))["entries"]) == 1


async def test_verify_bearer_rejects_forged_expired_and_unknown(container, settings):
    uid = await register(container)
    secret = settings.resolved_jwt_secret
    assert await verify_bearer(container, create_access_token(uid, secret, 5)) == uid
    for bad in (
        create_access_token(uid, "w" * 40, 5),  # wrong secret
        create_access_token(uid, secret, -1),  # expired
        create_access_token("ghost", secret, 5),  # valid signature, no such account
        "not-a-jwt",
    ):
        with pytest.raises(AuthenticationError):
            await verify_bearer(container, bad)
    verifier = JwtTokenVerifier(container)
    assert await verifier.verify_token("not-a-jwt") is None
    good = await verifier.verify_token(create_access_token(uid, secret, 5))
    assert good is not None and good.subject == uid


async def test_unauthenticated_tool_call_is_refused(container):
    async with Client(build_server(container)) as cl:  # no static user and no HTTP auth context
        assert "Not authenticated" in await call(cl, "get_profile", ok=False)


async def test_http_transport_requires_bearer_token(container):
    app = build_server(container, http_auth=True).streamable_http_app(stateless_http=True, json_response=True)
    with TestClient(app) as http:
        res = http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert res.status_code == 401
        res = http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Accept": "application/json, text/event-stream", "Authorization": "Bearer forged"},
        )
        assert res.status_code == 401


# ------------------------------------------------------------------ rate limiting
async def test_rate_limiter_sliding_window():
    now = [0.0]
    rl = InMemoryRateLimiter(2, clock=lambda: now[0])
    assert await rl.allow("u") and await rl.allow("u") and not await rl.allow("u")
    assert await rl.allow("other")  # per-user buckets
    now[0] = 61
    assert await rl.allow("u")


async def test_tools_are_rate_limited(settings):
    settings.mcp_rate_limit_per_minute = 2
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        uid = await register(c)
        async with client_for(c, uid) as cl:
            await call(cl, "get_profile")
            await call(cl, "get_profile")
            assert "Rate limit" in await call(cl, "get_profile", ok=False)
