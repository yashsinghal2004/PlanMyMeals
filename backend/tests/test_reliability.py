"""Exactly-once writes, clarification, correction, failure recovery, isolation and privacy, through the public API.

Each test checks the final database state, not only the reply."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import sqlite3
from contextlib import AsyncExitStack, ExitStack
from typing import Any

import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from planmymeals.api.app import create_app
from planmymeals.container import build_container
from planmymeals.core.metrics import Metrics
from planmymeals.core.scope import ACTIVE_ACTION, ActionScope
from planmymeals.core.security import decode_access_token
from planmymeals.db.repositories import MealLogRepo
from planmymeals.llm.openai_client import retry_counting_client
from planmymeals.services.actions import ActionBusyError
from planmymeals.services.tracking import to_servings
from test_agent import ScriptedChatModel, call, reply_of

ACTION = "action-0000001"
ROTI = {"food_id": "f001", "servings": 2, "meal_type": "lunch"}
LOG_ROTI = call("log_meal", {"items": [{"name": "roti", "quantity": 2, "meal_type": "lunch"}]})


def rows(settings, sql: str = "select food_name, servings from meal_logs order by id") -> list[tuple]:
    con = sqlite3.connect(settings.database_url.split("///", 1)[1])
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def register(c: TestClient, email: str = "a@example.com") -> dict[str, str]:
    token = c.post("/api/v1/auth/register", json={"email": email, "password": "password123"}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def send(c: TestClient, message: str, **extra: Any) -> list[dict]:
    with c.stream("POST", "/api/v1/chat/stream", json={"message": message, **extra}) as res:
        assert res.status_code == 200, res.read()
        return [json.loads(line[6:]) for line in res.iter_lines() if line.startswith("data: ")]


def one(events: list[dict], kind: str) -> dict:
    return next(e for e in events if e["type"] == kind)


@pytest.fixture
def app_with(settings):
    with ExitStack() as stack:

        def factory(script: list[AIMessage] | None = None) -> TestClient:
            model = ScriptedChatModel(script=script) if script else None
            c = stack.enter_context(TestClient(create_app(settings, chat_model=model)))
            c.headers.update(register(c))
            return c

        yield factory


def _fail(*_a: Any, **_k: Any) -> None:
    raise TimeoutError("SENTINEL-provider-detail")


class FlakyModel(ScriptedChatModel):
    """An entry that is the string "FAIL" raises a provider timeout instead of answering."""

    script: list[Any]

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        if self.script[min(self.calls, len(self.script) - 1)] == "FAIL":
            self.calls += 1
            _fail()
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.fixture
def flaky(settings):
    with ExitStack() as stack:

        def factory(script: list[Any]) -> tuple[TestClient, FlakyModel]:
            model = FlakyModel(script=script)
            c = stack.enter_context(TestClient(create_app(settings, chat_model=model)))
            c.headers.update(register(c))
            return c, model

        yield factory


# --------------------------------------------------------------------------- first milestone
@pytest.mark.parametrize("agent", [False, True], ids=["offline", "agent"])
def test_two_rotis_and_chicken_end_to_end(app_with, settings, agent):
    script = [
        call("log_meal", {"items": [{"name": "roti", "quantity": 2, "meal_type": "lunch"},
                                    {"name": "chicken", "meal_type": "lunch"}]}),
        AIMessage(content="Which chicken did you have?"),
    ]  # fmt: skip
    c = app_with(script if agent else None)
    first = send(c, "I had two rotis and chicken for lunch.", action_id=ACTION)
    question = one(first, "clarify")
    assert question["query"] == "chicken" and len(question["options"]) == 3
    assert rows(settings) == [("Plain Roti", 2.0)]  # the clear item is saved and the reply says so

    conv = one(first, "conversation")["id"]
    pick = next(o["value"] for o in question["options"] if "Grilled Chicken" in o["label"])
    answer = {"conversation_id": conv, "clarification_id": question["id"]}
    second = send(c, pick, action_id="answer-000001", **answer)
    assert one(second, "done")["provider"] == "code"  # no model is involved in applying the choice
    assert rows(settings) == [("Plain Roti", 2.0), ("Grilled Chicken Breast", 1.0)]

    send(c, pick, action_id="answer-000001", **answer)  # retried send
    third = send(c, pick, action_id="answer-000002", **answer)  # tapped again
    assert "already answered" in reply_of(third)
    assert len(rows(settings)) == 2

    day = c.get("/api/v1/meals").json()
    assert [(e["food_name"], e["servings"]) for e in day["entries"]] == rows(settings)
    assert day["totals"]["calories"] == 240 + 235


def test_cancelling_a_clarification_keeps_saved_items_once(app_with, settings):
    c = app_with()
    first = send(c, "I had 2 rotis and chicken for lunch")
    conv = one(first, "conversation")["id"]
    cancel = send(c, "cancel", conversation_id=conv)
    assert "didn't add chicken" in reply_of(cancel) and "2 x Plain Roti" in reply_of(cancel)
    send(c, "1", conversation_id=conv)  # nothing left to answer
    assert rows(settings) == [("Plain Roti", 2.0)]


def test_answer_in_one_chat_cannot_resolve_a_question_from_another(app_with, settings):
    c = app_with()
    send(c, "I had chicken for dinner")
    other = one(send(c, "help"), "conversation")["id"]
    send(c, "1", conversation_id=other)
    assert rows(settings) == []


def test_quantity_range_still_applies_after_clarification(app_with, settings):
    c = app_with()
    conv = one(send(c, "I had 500 chickens for lunch"), "conversation")["id"]
    assert "out of range" in reply_of(send(c, "1", conversation_id=conv))
    assert rows(settings) == []


@pytest.mark.parametrize("answer", ["2", "the second one", "grilled chicken please"])
def test_natural_answers_are_understood(app_with, settings, answer):
    c = app_with()
    conv = one(send(c, "I had chicken for lunch"), "conversation")["id"]
    send(c, answer, conversation_id=conv)
    assert [r[0] for r in rows(settings)] == ["Grilled Chicken Breast"]


# --------------------------------------------------------------------------- idempotency
def test_identical_meals_are_distinct_events_but_retries_are_not(app_with, settings):
    c = app_with()
    a = send(c, "I had 2 rotis for lunch", action_id=ACTION)
    b = send(c, "I had 2 rotis for lunch", action_id=ACTION)  # same action: replay
    assert reply_of(b) == reply_of(a) and one(b, "done")["replayed"]
    send(c, "I had 2 rotis for lunch", action_id="action-0000002")  # a second, real helping
    assert len(rows(settings)) == 2
    assert len(c.get("/api/v1/conversations").json()["conversations"]) == 2  # the replay created no extra chat


def test_reusing_an_action_id_for_something_else_is_rejected(app_with, settings):
    c = app_with()
    send(c, "I had 2 rotis", action_id=ACTION)
    res = c.post("/api/v1/chat/stream", json={"message": "I had dal", "action_id": ACTION})
    assert res.status_code == 422
    key = {"Idempotency-Key": ACTION}
    assert c.post("/api/v1/meals", json=ROTI, headers=key).status_code == 201  # separate namespace from chat
    assert c.post("/api/v1/meals", json={**ROTI, "servings": 3}, headers=key).status_code == 422
    assert [r[1] for r in rows(settings)] == [2.0, 2.0]


def test_two_users_may_use_the_same_key(app_with, settings):
    c = app_with()
    other = register(c, "b@example.com")
    for headers in ({}, other):
        for _ in range(2):
            c.post("/api/v1/meals", json=ROTI, headers={**headers, "Idempotency-Key": ACTION})
    assert rows(settings, "select count(*), count(distinct user_id) from meal_logs") == [(2, 2)]


async def test_concurrent_duplicates_write_once(settings):
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        token = await c.auth.register("a@example.com", "password123")
        user = decode_access_token(token, settings.resolved_jwt_secret)

        async def attempt() -> str:
            try:
                await c.turns.handle(user, "I had 2 rotis for lunch", action_id=ACTION)
            except ActionBusyError:
                return "busy"
            return "ok"

        outcomes = await asyncio.gather(*[attempt() for _ in range(12)])
        assert outcomes.count("ok") >= 1
        # and at the persistence boundary itself, with the action layer bypassed
        items = (await c.tracking.resolve([_item("dal")])).resolved
        ids = await asyncio.gather(*[c.tracking.log(user, items, key="k-same") for _ in range(12)])
        assert len({tuple(i) for i in ids}) == 1
    assert sorted(r[0] for r in rows(settings)) == ["Dal Tadka", "Plain Roti"]


def _item(name: str) -> Any:
    from planmymeals.domain.models import MealItemIn

    return MealItemIn(name=name, meal_type="lunch")


def test_rollback_saves_nothing_and_says_so_and_the_retry_works(app_with, settings, monkeypatch):
    c = app_with()
    original = MealLogRepo.add_many

    async def disk_full(self: MealLogRepo, items: Any) -> None:
        await original(self, items)  # rows flushed, then the transaction fails
        raise OSError("disk full")

    monkeypatch.setattr(MealLogRepo, "add_many", disk_full)
    events = send(c, "I had 2 rotis for lunch", action_id=ACTION)
    assert events[-1]["type"] == "error" and "nothing was saved" in events[-1]["message"]
    assert rows(settings) == [] and rows(settings, "select count(*) from write_receipts") == [(0,)]
    assert c.post("/api/v1/meals", json=ROTI).status_code == 503
    monkeypatch.setattr(MealLogRepo, "add_many", original)
    assert one(send(c, "I had 2 rotis for lunch", action_id=ACTION), "done")
    assert rows(settings) == [("Plain Roti", 2.0)]


def test_commit_succeeds_but_the_response_is_lost(app_with, settings, monkeypatch):
    from sqlalchemy.ext.asyncio import AsyncSessionTransaction

    c = app_with()
    original = AsyncSessionTransaction.__aexit__
    armed = {"on": False}

    async def commit_then_drop(self: Any, *exc: Any) -> Any:
        result = await original(self, *exc)
        session = self.session
        if armed["on"] and exc[0] is None and session.info.pop("write", False):
            armed["on"] = False
            raise ConnectionError("lost the acknowledgement")
        return result

    add = MealLogRepo.add_many

    async def mark(self: MealLogRepo, items: Any) -> None:
        self.s.info["write"] = True
        await add(self, items)

    monkeypatch.setattr(AsyncSessionTransaction, "__aexit__", commit_then_drop)
    monkeypatch.setattr(MealLogRepo, "add_many", mark)
    armed["on"] = True
    res = c.post("/api/v1/meals", json=ROTI, headers={"Idempotency-Key": ACTION})
    assert res.status_code == 201 and armed["on"] is False  # reconciled from the receipt, not reported as failed
    assert c.post("/api/v1/meals", json=ROTI, headers={"Idempotency-Key": ACTION}).status_code == 201
    assert rows(settings) == [("Plain Roti", 2.0)]


async def test_client_disconnect_does_not_lose_or_duplicate_the_write(settings):
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        token = await c.auth.register("a@example.com", "password123")
        user = decode_access_token(token, settings.resolved_jwt_secret)
        turn = await c.turns.open(user, "I had 2 rotis for lunch", action_id=ACTION)
        await anext(turn.events)  # the first event, then the client goes away
        await turn.events.aclose()
        await c.turns.drain()
        replay = await c.turns.open(user, "I had 2 rotis for lunch", action_id=ACTION)
        events = [e async for e in replay.events]
        assert any("Plain Roti" in e.get("content", "") for e in events) and events[-1]["replayed"]
    assert rows(settings) == [("Plain Roti", 2.0)]


def test_retry_after_restart_reconciles_a_half_finished_action(settings):
    """The process died after committing and before recording the outcome."""
    with TestClient(create_app(settings)) as c1:
        headers = register(c1)
        send_with = {"message": "I had 2 rotis for lunch", "action_id": ACTION}
        assert c1.post("/api/v1/chat/stream", json=send_with, headers=headers).status_code == 200
    con = sqlite3.connect(settings.database_url.split("///", 1)[1])
    con.execute("update actions set status='running', outcome=null, lease_until='2000-01-01 00:00:00.000000'")
    con.commit()
    con.close()
    with TestClient(create_app(settings)) as c2:
        c2.headers.update(headers)
        events = send(c2, "I had 2 rotis for lunch", action_id=ACTION)
        assert "already done" in reply_of(events) and one(events, "done")["saved"]
    assert rows(settings) == [("Plain Roti", 2.0)]


# --------------------------------------------------------------------------- provider failure
def test_provider_fails_after_the_write(flaky, settings):
    c, model = flaky([LOG_ROTI, "FAIL"])
    first = send(c, "I had 2 rotis", action_id=ACTION)
    assert "You don't need to send it again" in reply_of(first) and not any(e["type"] == "error" for e in first)
    calls = model.calls
    send(c, "I had 2 rotis", action_id=ACTION)
    assert model.calls == calls  # replayed, the model is not asked again
    assert rows(settings) == [("Plain Roti", 2.0)]


def test_provider_fails_before_any_write_uses_the_labelled_fallback(flaky, settings):
    c, _ = flaky(["FAIL"])
    events = send(c, "I had 2 rotis for lunch")
    assert one(events, "done")["provider"] == "offline-fallback"
    assert reply_of(events).startswith("The AI model is unavailable")
    assert rows(settings) == [("Plain Roti", 2.0)]
    assert 'pmm_turns_total{outcome="ok",provider="offline-fallback"} 1.0' in c.get("/metrics").text


def test_hung_model_times_out_into_the_fallback(settings):
    class Hung(ScriptedChatModel):
        async def _agenerate(self, *a: Any, **k: Any) -> Any:
            await asyncio.sleep(30)

    settings.turn_timeout_s = 0.3
    with TestClient(create_app(settings, chat_model=Hung(script=[AIMessage(content="x")]))) as c:
        c.headers.update(register(c))
        assert one(send(c, "I had 2 rotis for lunch"), "done")["provider"] == "offline-fallback"
        assert 'pmm_timeouts_total{op="turn"} 1.0' in c.get("/metrics").text


def test_model_repeating_a_tool_call_writes_once(app_with, settings):
    again = call("log_meal", LOG_ROTI.tool_calls[0]["args"], "c2")
    c = app_with([LOG_ROTI, again, AIMessage(content="All set.")])
    send(c, "I had 2 rotis")
    assert rows(settings) == [("Plain Roti", 2.0)]
    assert 'pmm_writes_total{kind="log",outcome="duplicate_prevented"} 1.0' in c.get("/metrics").text


def test_one_turn_may_make_two_different_writes(app_with, settings):
    dal = call("log_meal", {"items": [{"name": "dal", "meal_type": "dinner"}]}, "c2")
    c = app_with([LOG_ROTI, dal, AIMessage(content="All set.")])
    send(c, "2 rotis at lunch and dal at dinner")
    assert [r[0] for r in rows(settings)] == ["Plain Roti", "Dal Tadka"]


@pytest.mark.parametrize(
    "bad",
    [
        call("log_meal", {"items": "two rotis"}),  # wrong argument type
        call("log_meal", {}),  # missing argument
        call("delete_everything", {"user_id": "someone-else"}),  # no such tool
    ],
)
def test_wrong_tool_arguments_save_nothing(app_with, settings, bad):
    c = app_with([bad, AIMessage(content="I've logged it.")])
    events = send(c, "I had 2 rotis")
    assert reply_of(events) == "Nothing was saved from that message. Tell me what you ate, or check Today's log."
    assert rows(settings) == []


def test_tool_failing_after_commit_is_not_reported_as_failed(app_with, settings, monkeypatch):
    c = app_with([LOG_ROTI, AIMessage(content="All set.")])

    async def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("read replica down")

    container = c.app.state.container
    monkeypatch.setattr(container.tracking, "day_summary", boom)
    events = send(c, "I had 2 rotis")
    assert "Don't send it again" in reply_of(events)
    assert rows(settings) == [("Plain Roti", 2.0)]


# --------------------------------------------------------------------------- undo and correction
def test_undo_removes_one_entry_even_when_retried(app_with, settings):
    c = app_with()
    send(c, "I had 2 rotis for lunch")
    send(c, "I had dal for lunch")
    send(c, "undo that", action_id=ACTION)
    send(c, "undo that", action_id=ACTION)
    assert [r[0] for r in rows(settings)] == ["Plain Roti"]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("actually it was 3 rotis", ("Plain Roti", 3.0)),
        ("change the roti to 1", ("Plain Roti", 1.0)),
        ("replace the roti with jeera rice", ("Jeera Rice", 2.0)),
    ],
)
def test_correction_edits_in_place(app_with, settings, message, expected):
    c = app_with()
    send(c, "I had 2 rotis for lunch")
    assert "Corrected" in reply_of(send(c, message))
    assert rows(settings) == [expected]


def test_correct_log_tool_and_rest_edit(app_with, settings):
    fix = call("correct_log", {"food": "roti", "quantity": 3}, "c2")
    c = app_with([LOG_ROTI, AIMessage(content="ok"), fix, AIMessage(content="I've corrected it.")])
    send(c, "I had 2 rotis")
    assert reply_of(send(c, "no, three")) == "I've corrected it."
    assert rows(settings) == [("Plain Roti", 3.0)]
    log_id = c.get("/api/v1/meals").json()["entries"][0]["id"]
    day = c.patch(f"/api/v1/meals/{log_id}", json={"servings": 1}).json()
    assert day["totals"]["calories"] == 120
    other = register(c, "b@example.com")
    assert c.patch(f"/api/v1/meals/{log_id}", json={"servings": 5}, headers=other).status_code == 404
    assert rows(settings) == [("Plain Roti", 1.0)]


def test_unsupported_food_is_never_saved(app_with, settings):
    c = app_with()
    assert "couldn't find" in reply_of(send(c, "I had xqzvw for lunch"))
    assert rows(settings) == []


# --------------------------------------------------------------------------- isolation and erasure
def test_isolation_across_chats_feedback_logs_and_deletion(app_with, settings):
    c = app_with()
    conv = one(send(c, "I had 2 rotis and chicken for lunch", action_id=ACTION), "conversation")["id"]
    assert c.post(f"/api/v1/conversations/{conv}/feedback", json={"rating": "up"}).status_code == 204
    log_id = c.get("/api/v1/meals").json()["entries"][0]["id"]
    other = register(c, "b@example.com")
    assert c.get(f"/api/v1/conversations/{conv}", headers=other).status_code == 404
    assert c.post(f"/api/v1/conversations/{conv}/feedback", json={"rating": "down"}, headers=other).status_code == 404
    assert c.delete(f"/api/v1/meals/{log_id}", headers=other).status_code == 404
    hijack = c.post("/api/v1/chat/stream", json={"message": "1", "conversation_id": conv}, headers=other)
    assert hijack.status_code == 404
    assert c.delete("/api/v1/me", headers=other).status_code == 204
    assert rows(settings) == [("Plain Roti", 2.0)]  # the other account's deletion touched nothing of ours
    assert c.delete("/api/v1/me").status_code == 204
    for table in (
        "meal_logs",
        "chat_messages",
        "conversations",
        "actions",
        "write_receipts",
        "clarifications",
        "feedback",
    ):
        assert rows(settings, f"select count(*) from {table}")  # noqa: S608 == [(0,)], table


def _on_disk(path: str, needle: bytes) -> bool:
    from pathlib import Path

    return any(needle in p.read_bytes() for p in Path(path).parent.glob(Path(path).name + "*"))


def test_deleting_an_account_or_chat_erases_checkpoint_text(app_with, settings):
    c = app_with()
    first = one(send(c, "I am diabetic SENTINELCHAT"), "conversation")["id"]
    c.post("/api/v1/chat", json={"message": "SENTINELAPI hello"})
    assert _on_disk(settings.checkpoint_path, b"SENTINELCHAT")
    assert c.delete(f"/api/v1/conversations/{first}").status_code == 204
    assert not _on_disk(settings.checkpoint_path, b"SENTINELCHAT")
    assert c.delete("/api/v1/me").status_code == 204
    assert not _on_disk(settings.checkpoint_path, b"SENTINELAPI")


def test_logs_and_metrics_never_contain_what_the_user_typed(flaky, settings, caplog):
    bad_args = call("update_profile", {"age": "SENTINELARG"})
    c, _ = flaky([bad_args, "FAIL"])
    with caplog.at_level(logging.DEBUG, logger="planmymeals"):
        send(c, "SENTINELTEXT I have diabetes")
        send(c, "SENTINELTEXT again")
    records = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records if r.name.startswith("planmymeals"))
    metrics = c.get("/metrics").text
    for secret in ("SENTINELTEXT", "SENTINELARG", "SENTINEL-provider-detail", "password123", "a@example.com", "diabet"):
        assert secret not in records, secret
        assert secret not in metrics, secret


@pytest.mark.parametrize("unit", ["slice", "slices"])
def test_singular_and_plural_units_give_the_same_servings(catalog, unit):
    """Found by evals.agent: "2 slice bread" was saved as 2 servings (4 slices)."""
    bread = next(f for f in catalog if f.name == "Whole Wheat Bread")
    assert to_servings(bread, 2, unit, "bread") == 1


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("maine do roti khayi", [("Plain Roti", 2.0)]),
        ("lunch mein 2 roti aur dal khaya", [("Plain Roti", 2.0), ("Dal Tadka", 1.0)]),
        ("breakfast mein ek anda khaya", [("Boiled Egg", 1.0)]),
        ("kya maine roti khayi?", []),
        ("do you know dal", []),
    ],
)
def test_hinglish_reports(app_with, settings, message, expected):
    send(app_with(), message)
    assert rows(settings) == expected


def test_every_food_maps_its_own_serving_size_to_one_serving(catalog):
    """ "6 pieces chicken tikka" used to be saved as 6 servings (900 g), and likewise for other "N pieces" foods."""
    checked = 0
    for food in catalog:
        count, _, noun = food.serving.partition(" ")
        unit = noun.split()[0] if noun else ""
        if not count.replace(".", "").isdigit() or unit == "g":
            continue
        forms = {unit, unit.rstrip("s"), unit.rstrip("s") + "s"}
        for form in forms:
            assert to_servings(food, float(count), form, food.name.lower()) == pytest.approx(1), (food.name, form)
        checked += 1
    assert checked > 50


@pytest.mark.parametrize(
    ("name", "quantity", "unit", "servings"),
    [
        ("Idli", 2, "pieces", 1),
        ("Chicken Tikka", 3, None, 0.5),
        ("Dhokla", 1, "plate", 1),
        ("Plain Roti", 2, "piece", 2),
    ],
)
def test_piece_counts(catalog, name, quantity, unit, servings):
    food = next(f for f in catalog if f.name.startswith(name))
    assert to_servings(food, quantity, unit, name.lower()) == pytest.approx(servings)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("I haven't had roti today", []),
        ("I never ate paneer", []),
        ("I had no breakfast", []),
        ("should I have had rice", []),
        ("maine roti nahi khayi", []),
        ("maine aaj kuch nahi khaya", []),
        ("maine kya khaya", []),
        ("I had 2 rotis but no dal", [("Plain Roti", 2.0)]),
        ("I didn't have lunch but I had a banana", [("Banana", 1.0)]),
    ],
)
def test_negated_and_question_forms_do_not_write(app_with, settings, message, expected):
    """A probe found these being logged: the person was saying they had NOT eaten the thing."""
    send(app_with(), message)
    assert rows(settings) == expected


async def test_a_timeout_during_commit_is_still_known_as_saved(settings):
    """Found in review: cancelling a turn mid-commit left the row saved but unrecorded, so the fallback could re-run."""
    async with AsyncExitStack() as stack:
        c = await build_container(settings, stack)
        token = await c.auth.register("a@example.com", "password123")
        user = decode_access_token(token, settings.resolved_jwt_secret)
        scope = ActionScope(user, "api:cancel-during-commit")
        entered = asyncio.Event()

        async def slow(session):
            entered.set()
            await asyncio.sleep(0.2)
            return {"items": ["marker"]}

        async def write():
            ACTIVE_ACTION.set(scope)
            await c.tracking._write(user, "log", {"n": 1}, slow)

        task = asyncio.create_task(write())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [w["items"] for w in scope.writes] == [["marker"]]


def test_cancel_with_nothing_open_never_reaches_the_model(app_with, settings):
    """Seen with a real model: a second "cancel" made it call undo_last_log and delete the saved rotis."""
    items = [{"name": "roti", "quantity": 2}, {"name": "chicken"}]
    replies = [AIMessage(content="Which chicken?"), call("undo_last_log", {}), AIMessage(content="Removed.")]
    c = app_with([call("log_meal", {"items": items}), *replies])
    send(c, "I had 2 rotis and chicken for lunch")
    for _ in range(2):
        send(c, "cancel")
    assert rows(settings) == [("Plain Roti", 2.0)]


@pytest.mark.parametrize(
    "message",
    [
        "I had 2 rotis for lunch but don't log it",
        "Don't log anything. I had 2 rotis for lunch",
        "I had 2 rotis for lunch, just tell me the calories, do not save",
        "Log 2 rotis for lunch and also don’t record anything",
    ],
)
def test_conflicting_instructions_write_nothing_even_if_the_model_tries(app_with, settings, message):
    c = app_with([call("log_meal", {"items": [{"name": "roti", "quantity": 2}]}), AIMessage(content="Logged.")])
    assert "saved nothing" in json.dumps(send(c, message))
    assert rows(settings) == []


def test_reminders_to_log_are_not_read_as_instructions_not_to(app_with, settings):
    c = app_with([call("log_meal", {"items": [{"name": "roti", "quantity": 2}]}), AIMessage(content="Logged.")])
    send(c, "don't forget to log 2 rotis for lunch")
    assert rows(settings) == [("Plain Roti", 2.0)]


async def test_model_sdk_retries_are_counted():
    """The SDK retries inside one call, so without this the metric never sees them. Goes through ChatOpenAI."""
    http = importlib.import_module(openai.DefaultAsyncHttpxClient.__mro__[1].__module__.split(".")[0])
    attempts: list[str] = []
    answer = {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    }

    def handler(request):
        attempts.append(request.headers["x-stainless-retry-count"])
        if len(attempts) == 1:
            return http.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}})
        return http.Response(200, json=answer)

    metrics = Metrics()
    hooks = retry_counting_client(metrics, "agent").event_hooks
    async with openai.DefaultAsyncHttpxClient(transport=http.MockTransport(handler), event_hooks=hooks) as client:
        model = ChatOpenAI(model="m", api_key="not-a-key", base_url="http://model.test/v1", http_async_client=client)
        assert (await model.ainvoke("hi")).content == "ok"
    assert attempts == ["0", "1"]
    assert 'pmm_llm_retries_total{client="agent"} 1.0' in metrics.render().decode()
