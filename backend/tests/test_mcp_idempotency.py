"""MCP writes: `request_id` makes a lost response safe to retry."""

from __future__ import annotations

from contextlib import AsyncExitStack

from mcp.client import Client

from planmymeals.container import build_container
from planmymeals.core.security import decode_access_token
from planmymeals.mcp_server.server import build_server


async def test_retry_with_request_id_writes_once(settings):
    async with AsyncExitStack() as stack:
        container = await build_container(settings, stack)
        token = await container.auth.register("m@example.com", "password123")
        user = decode_access_token(token, settings.resolved_jwt_secret)

        async def logged() -> int:
            return len((await container.tracking.day_summary(user, container.tracking.clock().date(), None)).entries)

        async with Client(build_server(container, static_user_id=user)) as client:
            args = {"items": [{"name": "roti", "quantity": 2, "meal_type": "lunch"}], "request_id": "mcp-req-0001"}
            first = await client.call_tool("log_meal", args)
            second = await client.call_tool("log_meal", args)
            assert first.structured_content == second.structured_content and await logged() == 1
            changed = {**args, "items": [{"name": "dal", "meal_type": "lunch"}]}
            assert (await client.call_tool("log_meal", changed)).is_error
            single = {"food_id": "f001", "meal_type": "lunch", "request_id": "mcp-req-0002"}
            await client.call_tool("log_food", single)
            await client.call_tool("log_food", single)
            assert await logged() == 2
