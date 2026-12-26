"""Replay protection with two app instances sharing one database, checked on the rows.

SQLite by default. Set PMM_TEST_DATABASE_URL to an empty, disposable database to run the same checks elsewhere, e.g.
`postgresql+asyncpg://postgres:pw@127.0.0.1:5433/pmm_test`."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from planmymeals.api.app import create_app

ROTI = {"food_id": "f001", "servings": 2, "meal_type": "lunch"}


@pytest.fixture
def database_url(settings) -> str:
    if url := os.environ.get("PMM_TEST_DATABASE_URL"):
        settings.database_url = url
    return settings.database_url


@pytest.fixture
def instances(settings, database_url):
    """Two independent processes' worth of app: separate engines and in-memory locks, one database."""
    with TestClient(create_app(settings)) as first, TestClient(create_app(settings)) as second:
        yield first, second


def register(client: TestClient) -> dict[str, str]:
    email = f"{uuid.uuid4().hex}@example.com"
    res = client.post("/api/v1/auth/register", json={"email": email, "password": "password123"})
    return {"Authorization": f"Bearer {res.json()['access_token']}", "x-email": email}


def rows(url: str, email: str) -> dict[str, list]:
    """What the database holds for one account: meal rows and write receipts."""

    async def query() -> dict[str, list]:
        engine = create_async_engine(url)
        try:
            async with engine.connect() as con:
                uid = (await con.execute(text("select id from users where email=:e"), {"e": email})).scalar_one()
                meals = await con.execute(
                    text("select food_name, servings from meal_logs where user_id=:u order by id"), {"u": uid}
                )
                receipts = await con.execute(text("select kind from write_receipts where user_id=:u"), {"u": uid})
                return {"meals": [tuple(r) for r in meals], "receipts": [r[0] for r in receipts]}
        finally:
            await engine.dispose()

    return asyncio.run(query())


def chat(client: TestClient, headers: dict, message: str, action: str) -> tuple[int, list[dict]]:
    body = {"message": message, "action_id": action}
    with client.stream("POST", "/api/v1/chat/stream", json=body, headers=headers) as res:
        if res.status_code != 200:
            res.read()
            return res.status_code, []
        return 200, [json.loads(line[6:]) for line in res.iter_lines() if line.startswith("data: ")]


def parallel(n: int, fn: Any) -> list:
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(fn, range(n)))


def test_concurrent_chat_sends_across_instances_write_once(instances, database_url):
    headers = register(instances[0])
    action = uuid.uuid4().hex
    results = parallel(8, lambda i: chat(instances[i % 2], headers, "I had 2 rotis for lunch", action))
    assert {status for status, _ in results} <= {200, 409} and any(status == 200 for status, _ in results)
    assert rows(database_url, headers["x-email"]) == {"meals": [("Plain Roti", 2.0)], "receipts": ["log"]}
    status, events = chat(instances[1], headers, "I had 2 rotis for lunch", action)
    assert status == 200 and all(e.get("replayed") for e in events)


def test_concurrent_rest_writes_across_instances_write_once(instances, database_url):
    headers = {**register(instances[0]), "Idempotency-Key": uuid.uuid4().hex}
    codes = parallel(8, lambda i: instances[i % 2].post("/api/v1/meals", json=ROTI, headers=headers).status_code)
    assert set(codes) <= {200, 201, 409} and any(c < 300 for c in codes), codes
    assert rows(database_url, headers["x-email"])["meals"] == [("Plain Roti", 2.0)]


def test_concurrent_sends_of_one_key_with_different_payloads_accept_only_one(instances, database_url):
    headers = {**register(instances[0]), "Idempotency-Key": uuid.uuid4().hex}

    def post(i: int) -> int:
        return instances[i % 2].post("/api/v1/meals", json={**ROTI, "servings": 1 + i}, headers=headers).status_code

    codes = parallel(6, post)
    assert sum(c < 300 for c in codes) == 1 and set(c for c in codes if c >= 300) <= {409, 422}, codes
    saved = rows(database_url, headers["x-email"])
    assert len(saved["meals"]) == 1 and saved["receipts"] == ["log"]


def test_one_account_cannot_replay_correct_or_undo_anothers_entry(instances, database_url):
    first, second = instances
    a, b = register(first), register(second)
    action = uuid.uuid4().hex
    assert chat(first, a, "I had 2 rotis for lunch", action)[0] == 200
    status, events = chat(second, b, "I had 2 rotis for lunch", action)  # same key, someone else: a new write
    assert status == 200 and not any(e.get("replayed") for e in events)
    chat(second, b, "actually it was 4 rotis", uuid.uuid4().hex)
    chat(second, b, "undo that", uuid.uuid4().hex)
    chat(second, b, "undo that", uuid.uuid4().hex)
    log_id = first.get("/api/v1/meals", headers=a).json()["entries"][0]["id"]
    assert second.patch(f"/api/v1/meals/{log_id}", json={"servings": 9}, headers=b).status_code == 404
    assert second.delete(f"/api/v1/meals/{log_id}", headers=b).status_code == 404
    assert rows(database_url, a["x-email"])["meals"] == [("Plain Roti", 2.0)]
    assert rows(database_url, b["x-email"])["meals"] == []
