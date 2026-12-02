"""Revocable API tokens + the real MCP entry points (stdio subprocess, streamable HTTP)."""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone

import pytest
from mcp import Client, StdioServerParameters
from starlette.testclient import TestClient

from planmymeals.container import build_container
from planmymeals.core.config import get_settings
from planmymeals.mcp_server import __main__ as cli
from planmymeals.mcp_server.identity import AuthenticationError, verify_bearer
from planmymeals.mcp_server.server import PlanMyMealsMCP, build_server
from planmymeals.services.tokens import MAX_TOKENS_PER_USER, TokenLimitError, TokenService, digest


@pytest.fixture
async def container(settings):
    async with AsyncExitStack() as stack:
        yield await build_container(settings, stack)


async def make_user(container, email="a@example.com") -> str:
    await container.auth.register(email, "password123")
    async with container.sessionmaker() as s:
        from planmymeals.db.repositories import UserRepo

        return (await UserRepo(s).by_email(email)).id


# ------------------------------------------------------------------ token service
async def test_token_roundtrip_and_only_the_hash_is_stored(container):
    uid = await make_user(container)
    issued = await container.tokens.issue(uid, "claude desktop", days=30)
    assert issued.secret.startswith("pmm_") and len(issued.secret) > 40
    assert await container.tokens.verify(issued.secret) == uid
    rows = await container.tokens.list(uid)
    assert len(rows) == 1 and rows[0].token_hash == digest(issued.secret)
    assert issued.secret not in {rows[0].token_hash, rows[0].name, rows[0].id}


async def test_token_unknown_expired_revoked_and_deleted_account(container):
    uid = await make_user(container)
    now = [datetime.now(timezone.utc)]
    svc = TokenService(container.sessionmaker, clock=lambda: now[0])

    assert await svc.verify("pmm_nonsense") is None
    short = await svc.issue(uid, "short", days=1)
    forever = await svc.issue(uid, "forever", days=None)
    revoked = await svc.issue(uid, "revoked", days=30)
    assert await svc.revoke(uid, revoked.id) is True
    assert await svc.verify(revoked.secret) is None

    now[0] += timedelta(days=2)
    assert await svc.verify(short.secret) is None  # expired
    assert await svc.verify(forever.secret) == uid  # no expiry

    await container.auth.delete_account(uid)  # FK cascade must also remove tokens
    assert await svc.verify(forever.secret) is None


async def test_user_cannot_revoke_someone_elses_token(container):
    a, b = await make_user(container, "a@example.com"), await make_user(container, "b@example.com")
    token = await container.tokens.issue(a, "mine")
    assert await container.tokens.revoke(b, token.id) is False
    assert await container.tokens.verify(token.secret) == a


async def test_active_token_cap(container):
    uid = await make_user(container)
    for i in range(MAX_TOKENS_PER_USER):
        await container.tokens.issue(uid, f"t{i}")
    with pytest.raises(TokenLimitError):
        await container.tokens.issue(uid, "one too many")


async def test_verify_bearer_accepts_api_tokens_and_rejects_bad_ones(container):
    uid = await make_user(container)
    issued = await container.tokens.issue(uid, "x")
    assert await verify_bearer(container, issued.secret) == uid
    with pytest.raises(AuthenticationError):
        await verify_bearer(container, "pmm_" + "A" * 43)


async def test_running_stdio_session_notices_revocation(container):
    uid = await make_user(container)
    issued = await container.tokens.issue(uid, "stdio")
    app = PlanMyMealsMCP(container, static_user_id=uid, static_token=issued.secret)
    await app.reverify()  # fresh: fine
    await container.tokens.revoke(uid, issued.id)
    await app.reverify()  # inside the re-verify window: still cached
    app._verified_at -= app.REVERIFY_SECONDS + 1
    with pytest.raises(Exception, match="no longer valid"):
        await app.reverify()


# ------------------------------------------------------------------ real entry points
def _child_env(settings, token: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMM_", "OPENAI"))}
    env.update(
        PMM_ENV="test",
        PMM_DATABASE_URL=settings.database_url,
        PMM_CHECKPOINT_PATH=settings.checkpoint_path,
        PMM_JWT_SECRET=settings.jwt_secret,
        PMM_LLM_PROVIDER="rule_based",
        PMM_MCP_TOKEN=token,
    )
    return env


async def test_stdio_server_as_a_real_subprocess(container, settings, tmp_path):
    uid = await make_user(container)
    token = (await container.tokens.issue(uid, "e2e")).secret
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "planmymeals.mcp_server", "stdio"],
        env=_child_env(settings, token),
        cwd=str(tmp_path),
    )
    async with Client(params) as cl:
        tools = {t.name for t in (await cl.list_tools()).tools}
        assert {"update_profile", "generate_meal_plan", "log_meal"} <= tools
        res = await cl.call_tool(
            "update_profile",
            {
                "age": 30,
                "sex": "female",
                "weight_kg": 65,
                "height_cm": 165,
                "activity_level": "light",
                "goal_type": "maintain",
            },
        )
        assert res.structured_content["missing_fields"] == []
        targets = await cl.call_tool("get_nutrition_targets", {})
        assert targets.structured_content["calories"] > 1200
        # stdout carries only protocol frames: reaching this line proves logging stayed on stderr


async def test_stdio_server_refuses_to_start_with_a_bad_or_missing_token(settings, monkeypatch):
    for key, value in (("PMM_MCP_TOKEN", "pmm_" + "B" * 43), ("PMM_MCP_TOKEN", "")):
        monkeypatch.setenv("PMM_ENV", "test")
        monkeypatch.setenv("PMM_DATABASE_URL", settings.database_url)
        monkeypatch.setenv("PMM_CHECKPOINT_PATH", settings.checkpoint_path)
        monkeypatch.setenv("PMM_JWT_SECRET", settings.jwt_secret)
        monkeypatch.setenv("PMM_LLM_PROVIDER", "rule_based")
        monkeypatch.setenv(key, value)
        get_settings.cache_clear()
        with pytest.raises(SystemExit):
            await cli.serve_stdio()
    get_settings.cache_clear()


async def test_http_server_refuses_public_bind_without_allowed_host():
    with pytest.raises(SystemExit, match="allowed-host"):
        await cli.serve_http("0.0.0.0", 8001, [])  # noqa: S104


async def test_http_transport_serves_tools_to_a_valid_token_only(container):
    uid = await make_user(container)
    token = (await container.tokens.issue(uid, "http")).secret
    app = build_server(container, http_auth=True).streamable_http_app(stateless_http=True, json_response=True)
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    with TestClient(app, base_url="http://127.0.0.1:8001") as http:
        assert http.get("/health").json()["status"] == "ok"  # liveness is open, and exposes no data
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        assert http.post("/mcp", json=body, headers=headers).status_code == 401
        bad = http.post("/mcp", json=body, headers={**headers, "Authorization": "Bearer pmm_forged"})
        assert bad.status_code == 401
        ok = http.post("/mcp", json=body, headers={**headers, "Authorization": f"Bearer {token}"})
        assert ok.status_code == 200
        names = {t["name"] for t in ok.json()["result"]["tools"]}
        assert "generate_meal_plan" in names

        call = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "get_profile", "arguments": {}},
        }
        res = http.post("/mcp", json=call, headers={**headers, "Authorization": f"Bearer {token}"})
        assert res.status_code == 200 and "missing_fields" in res.json()["result"]["structuredContent"]


async def test_token_and_revoke_cli_commands(settings, monkeypatch, capsys):
    monkeypatch.setenv("PMM_ENV", "test")
    monkeypatch.setenv("PMM_DATABASE_URL", settings.database_url)
    monkeypatch.setenv("PMM_CHECKPOINT_PATH", settings.checkpoint_path)
    monkeypatch.setenv("PMM_JWT_SECRET", settings.jwt_secret)
    monkeypatch.setenv("PMM_LLM_PROVIDER", "rule_based")
    get_settings.cache_clear()
    async with AsyncExitStack() as stack:
        container = await build_container(get_settings(), stack)
        await container.auth.register("cli@example.com", "password123")

        with pytest.raises(SystemExit, match="Invalid email or password"):
            await cli.issue_token("cli@example.com", "wrong-password", "x", 30)

        await cli.issue_token("cli@example.com", "password123", "laptop", 30)
        out = capsys.readouterr()
        secret = out.out.strip()
        token_id = out.err.split("token id:")[1].split()[0]
        assert secret.startswith("pmm_") and secret not in out.err  # the secret goes to stdout only
        uid = await container.tokens.verify(secret)
        assert uid is not None

        await cli.revoke_token("cli@example.com", "password123", token_id)
        assert "revoked" in capsys.readouterr().err
        assert await container.tokens.verify(secret) is None
    get_settings.cache_clear()
