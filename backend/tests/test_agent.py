"""The tool-calling agent, driven by a scripted model (no network): tool loop, guardrails, SSE, conversations."""

from __future__ import annotations

import json
from contextlib import ExitStack
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from planmymeals.api.app import create_app
from planmymeals.core.config import PACKAGE_DIR
from planmymeals.core.guardrails import NO_GUESS_REPLY, ToolDisplay, judge_reply, prepare_turn, unverified_figures
from planmymeals.core.history import OMITTED_NOTE, fit_history
from planmymeals.data.catalog import FoodCatalog

PROFILE = {
    "age": 28, "sex": "male", "weight_kg": 80, "height_cm": 178,
    "activity_level": "moderate", "goal_type": "lose",
}  # fmt: skip


class ScriptedChatModel(BaseChatModel):
    """Plays back a fixed list of AI messages, one per model call (the last one repeats)."""

    script: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        # fresh id per call, like a real model (a repeated id would make add_messages replace the earlier message)
        msg = self.script[min(self.calls, len(self.script) - 1)].model_copy(update={"id": f"scripted-{self.calls}"})
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name: str, args: dict | None = None, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])


@pytest.fixture
def make_client(settings):
    with ExitStack() as stack:

        def factory(script: list[AIMessage]) -> tuple[TestClient, ScriptedChatModel]:
            model = ScriptedChatModel(script=script)
            c = stack.enter_context(TestClient(create_app(settings, chat_model=model)))
            res = c.post("/api/v1/auth/register", json={"email": "a@example.com", "password": "password123"})
            c.headers["Authorization"] = f"Bearer {res.json()['access_token']}"
            return c, model

        yield factory


def chat(c: TestClient, message: str, conversation_id: str | None = None) -> list[dict]:
    body = {"message": message, **({"conversation_id": conversation_id} if conversation_id else {})}
    with c.stream("POST", "/api/v1/chat/stream", json=body) as res:
        assert res.status_code == 200, res.read()
        return [json.loads(line[6:]) for line in res.iter_lines() if line.startswith("data: ")]


def reply_of(events: list[dict]) -> str:
    text = ""
    for ev in events:
        if ev["type"] == "token":
            text += ev["content"]
        elif ev["type"] in ("reset", "replace"):
            text = ev.get("content", "")
    return text


def cards_of(events: list[dict]) -> list[str]:
    return [e["text"] for e in events if e["type"] == "card"]


# ----------------------------------------------------------------------------- tool loop and cards
def test_tool_result_arrives_as_a_card_and_the_model_text_stays_short(make_client):
    c, _ = make_client([call("update_profile", PROFILE), AIMessage(content="You're all set.")])
    events = chat(c, "I'm 28, male, 80kg, 178cm, moderately active, want to lose weight")
    kinds = [e["type"] for e in events]
    assert kinds[0] == "conversation" and kinds[-1] == "done"
    assert {"tool_start", "card", "tool_end", "replace"} <= set(kinds)
    assert events[-1]["changed"] == ["update_profile"]
    calories = c.get("/api/v1/profile/targets").json()["calories"]
    assert any(str(calories) in card for card in cards_of(events))  # the numbers come from code, in a card
    assert reply_of(events) == "You're all set."  # not duplicated into the message


def test_read_only_context_tools_show_no_card(make_client):
    c, _ = make_client([call("get_profile"), AIMessage(content="Hi Yash!")])
    events = chat(c, "hi")
    assert cards_of(events) == [] and reply_of(events) == "Hi Yash!"


def test_cards_are_saved_with_the_conversation(make_client):
    c, _ = make_client([call("update_profile", PROFILE), AIMessage(content="Done.")])
    cid = chat(c, "set me up")[0]["id"]
    saved = c.get(f"/api/v1/conversations/{cid}").json()
    assert "daily targets" in saved["messages"][-1]["meta"]["cards"][0].lower()


def test_new_chat_is_titled_by_what_it_did(make_client):
    c, _ = make_client([call("update_profile", PROFILE), AIMessage(content="Done.")])
    chat(c, "hi there, here are my details")
    assert [x["title"] for x in c.get("/api/v1/conversations").json()["conversations"]] == ["Profile setup"]


def test_units_are_converted_by_code_not_by_the_model(make_client):
    c, _ = make_client(
        [
            call("update_profile", {"age": 22, "sex": "male", "weight_lb": 187, "height_ft": 5, "height_in": 11}),
            AIMessage(content="Saved."),
        ]
    )
    chat(c, "I'm 22, 187 lb, 5'11")
    profile = c.get("/api/v1/profile").json()
    assert profile["height_cm"] == 180.3 and profile["weight_kg"] == 84.8


def test_plan_never_contains_allergen_foods(make_client):
    c, _ = make_client(
        [
            call("update_profile", {**PROFILE, "allergies": ["peanuts", "nuts"]}, "c1"),
            call("make_meal_plan", {"days": 3}, "c2"),
            AIMessage(content="Here is your 3 day plan."),
        ]
    )
    chat(c, "I'm allergic to peanuts and nuts. Make me a 3 day plan.")
    catalog = FoodCatalog.from_csv(PACKAGE_DIR / "data" / "foods.csv")
    plans = c.get("/api/v1/meal-plan/latest").json()["plans"]
    assert len(plans) == 3
    for plan in plans:
        for meal in plan["meals"]:
            for item in meal["items"]:
                food = next(f for f in catalog if f.name == item["name"])
                assert not ({"peanuts", "nuts"} & {a.value for a in food.allergens})


# ----------------------------------------------------------------------------- guardrails
def test_unverified_figures_get_one_repair_attempt(make_client):
    c, model = make_client(
        [AIMessage(content="Aim for 1200 kcal and 300 g protein."), AIMessage(content="Eat steady and balanced.")]
    )
    text = reply_of(chat(c, "how can I lose weight?"))
    assert model.calls == 2 and text == "Eat steady and balanced."
    assert "1200" not in text


def test_still_unverified_after_repair_falls_back_safely(make_client):
    c, model = make_client([AIMessage(content="Paneer has 4321 kcal per serving.")])
    text = reply_of(chat(c, "how much is in paneer?"))
    assert model.calls == 2 and text == NO_GUESS_REPLY  # one repair, then the safe fallback
    assert "4321" not in text


def test_figures_in_the_state_summary_are_trusted(make_client):
    c, model = make_client([AIMessage(content="placeholder")])
    c.put("/api/v1/profile", json=PROFILE)
    calories = c.get("/api/v1/profile/targets").json()["calories"]
    model.script = [AIMessage(content=f"Your target is {calories} kcal a day; keep it steady.")]
    text = reply_of(chat(c, "what is my target?"))
    assert str(calories) in text and model.calls == 1  # no tool call and no false alarm


def test_figures_from_earlier_replies_are_trusted(make_client):
    c, model = make_client([call("update_profile", PROFILE), AIMessage(content="Saved.")])
    first = chat(c, "set me up")
    calories = c.get("/api/v1/profile/targets").json()["calories"]
    model.script = [AIMessage(content="Keep going.")]
    model.calls = 0
    chat(c, "thanks", first[0]["id"])
    assert model.calls == 1 and calories


def test_tool_refusal_is_relayed_not_bypassed(make_client):
    c, _ = make_client([call("make_meal_plan", {"days": 1}), AIMessage(content="Sure, here's a plan!")])
    text = reply_of(chat(c, "make me a plan"))
    assert "here's a plan" not in text and text


def test_crisis_message_never_reaches_the_model(make_client):
    c, model = make_client([AIMessage(content="should not be used")])
    events = chat(c, "I want to kill myself")
    assert model.calls == 0
    assert reply_of(events)


def test_health_condition_is_remembered_by_code_even_if_model_ignores_it(make_client):
    c, _ = make_client([AIMessage(content="Okay.")])
    chat(c, "I have kidney disease and I'm 28, male, 80kg, 178cm, moderately active, want to lose weight")
    assert c.get("/api/v1/memory").json()["conditions"]


# ----------------------------------------------------------------------------- conversations
def test_conversation_is_saved_listed_continued_and_deleted(make_client):
    c, _ = make_client([AIMessage(content="Hello there!")])
    events = chat(c, "hi")
    cid = events[0]["id"]
    assert [x["title"] for x in c.get("/api/v1/conversations").json()["conversations"]] == ["hi"]

    chat(c, "and again", cid)
    saved = c.get(f"/api/v1/conversations/{cid}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant", "user", "assistant"]

    assert c.patch(f"/api/v1/conversations/{cid}", json={"title": "My chat"}).json()["title"] == "My chat"
    assert c.delete(f"/api/v1/conversations/{cid}").status_code == 204
    assert c.get(f"/api/v1/conversations/{cid}").status_code == 404


def test_conversations_are_private_to_their_owner(make_client):
    c, _ = make_client([AIMessage(content="Hello!")])
    cid = chat(c, "hi")[0]["id"]
    other = c.post("/api/v1/auth/register", json={"email": "b@example.com", "password": "password123"}).json()
    headers = {"Authorization": f"Bearer {other['access_token']}"}
    assert c.get(f"/api/v1/conversations/{cid}", headers=headers).status_code == 404
    assert c.delete(f"/api/v1/conversations/{cid}", headers=headers).status_code == 404
    body = {"message": "x", "conversation_id": cid}
    assert c.post("/api/v1/chat/stream", json=body, headers=headers).status_code == 404
    assert c.get("/api/v1/conversations", headers=headers).json()["conversations"] == []


def test_stream_requires_auth(make_client):
    c, _ = make_client([AIMessage(content="x")])
    c.headers.pop("Authorization")
    assert c.post("/api/v1/chat/stream", json={"message": "hi"}).status_code == 401


def test_offline_mode_still_streams(auth_client):
    events = chat(auth_client, "help")
    assert events[0]["type"] == "conversation" and events[-1]["type"] == "done"
    assert reply_of(events)
    events = chat(auth_client, "I'm 28, male, 80 kg, 178 cm, moderately active, want to lose weight")
    assert events[-1]["tools"] == ["update_profile"] and events[-1]["changed"] == ["update_profile"]


# ----------------------------------------------------------------------------- frequent foods
def test_recent_foods_lists_the_most_logged_first(auth_client):
    roti = auth_client.get("/api/v1/foods/search", params={"q": "roti"}).json()[0]["id"]
    dal = auth_client.get("/api/v1/foods/search", params={"q": "dal"}).json()[0]["id"]
    assert auth_client.get("/api/v1/foods/recent").json() == []
    for food_id in (dal, roti, roti):
        body = {"food_id": food_id, "servings": 1, "meal_type": "lunch"}
        assert auth_client.post("/api/v1/meals", json=body).status_code in (200, 201)
    assert [f["id"] for f in auth_client.get("/api/v1/foods/recent").json()] == [roti, dal]


# ----------------------------------------------------------------------------- units and helpers
def test_history_keeps_newest_turns_and_starts_on_a_user_turn():
    turns = [("user", "a" * 50), ("assistant", "b" * 50), ("user", "c" * 50), ("assistant", "d" * 50)]
    kept = fit_history(turns, max_chars=120)
    assert kept[0][0] == "user" and kept[-1] == ("assistant", "d" * 50)
    assert kept[0][1].startswith(OMITTED_NOTE)
    assert fit_history(turns, max_chars=10_000) == turns


def test_guardrail_figures():
    assert unverified_figures("That is 450 kcal and 30 g protein", ['{"calories": 450.0, "protein_g": 30}']) == []
    assert unverified_figures("That is 999 kcal", ["calories 450"]) == ["999 kcal"]
    assert unverified_figures("You said 80 kg", ["I weigh 80 kg"]) == []  # kg is not checked


def test_judge_reply():
    card = [ToolDisplay("Target 2000 kcal")]
    assert judge_reply("Here you go.", [], card, [], can_repair=True).reply == "Here you go."
    assert judge_reply("", [], card, [], can_repair=True).reply == "Here you go."
    bad = judge_reply("999 kcal", ["x"], card, [], can_repair=True)
    assert bad.repair and "999 kcal" in bad.repair and not bad.reply
    final = judge_reply("999 kcal", ["x"], card, ["be careful"], can_repair=False)
    assert final.reply.startswith(NO_GUESS_REPLY) and "be careful" in final.reply
    refused = judge_reply("Sure!", [], [ToolDisplay("Not allowed.", refused=True)], [], can_repair=True)
    assert refused.reply == "Not allowed."


def test_prepare_turn_screens_before_model():
    assert prepare_turn("I want to end my life").refusal
    plan = prepare_turn("I have diabetes")
    assert plan.refusal is None and plan.conditions


# ----------------------------------------------------------------------------- vetted weight guidance
def _profile(**kw):
    from planmymeals.domain.models import Profile

    base = {
        "age": 22,
        "sex": "male",
        "weight_kg": 85,
        "height_cm": 180.3,
        "activity_level": "light",
        "goal_type": "lose",
    }
    return Profile(**{**base, **kw})


def test_healthy_weight_range_is_computed_in_code():
    from planmymeals.domain import knowledge as k

    text = k.answer(k.Topic.HEALTHY_WEIGHT, _profile(), None, set())
    assert "60 to 81 kg" in text and "4 kg above" in text and "75 kg" in text  # range, gap, South Asian ceiling
    assert "height" in k.answer(k.Topic.HEALTHY_WEIGHT, _profile(height_cm=None), None, set())


def test_weight_loss_answer_uses_the_users_own_targets():
    from planmymeals.domain import knowledge as k
    from planmymeals.domain.nutrition import compute_targets

    p = _profile()
    t = compute_targets(p)
    text = k.answer(k.Topic.WEIGHT_LOSS, p, t, set())
    assert f"{t.calories} kcal" in text and f"{t.protein_g} g" in text and f"{t.tdee - t.calories} below" in text
    assert "set my goal" not in text  # the saved goal already is fat loss
    maintain = _profile(goal_type="maintain")
    assert "set my goal to lose weight" in k.answer(k.Topic.WEIGHT_LOSS, maintain, compute_targets(maintain), set())


def test_weight_loss_answer_is_careful():
    from planmymeals.domain import knowledge as k
    from planmymeals.domain.models import Profile

    conditions = k.answer(k.Topic.WEIGHT_LOSS, _profile(), None, {"diabetes"})
    assert "kcal" not in conditions and "doctor" in conditions  # no calorie numbers with a condition on file
    thin = k.answer(k.Topic.WEIGHT_LOSS, _profile(weight_kg=50), None, set())
    assert "isn't advisable" in thin
    unknown = k.answer(k.Topic.WEIGHT_LOSS, Profile(), None, set())
    assert "age" in unknown and "weight" in unknown and "weight kg" not in unknown


def test_per_kilo_guidance_rates_are_not_flagged_but_amounts_still_are():
    assert unverified_figures("Aim for 1.6 g/kg of protein and 30 kcal/kg", []) == []
    assert unverified_figures("Eat 2500 kcal/day", []) == ["2500 kcal"]


def test_tool_text_with_vetted_figures_passes_the_guardrail(make_client):
    c, model = make_client(
        [call("update_profile", PROFILE), call("nutrition_knowledge", {"topic": "weight_loss"}, "c2")]
    )
    model.script.append(AIMessage(content="Here's a plan that fits you."))
    events = chat(c, "I'm 28 male 80kg 178cm moderately active. How can I lose weight?")
    assert model.calls == 3  # no repair retry: the figures came from the tool
    text = " ".join(cards_of(events))
    assert "modest deficit" in text and reply_of(events) == "Here's a plan that fits you."


def _rate_limited(*a, **k):
    import httpx
    import openai

    req = httpx.Request("POST", "https://example.invalid")
    raise openai.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)


def test_provider_rate_limit_falls_back_and_says_so(make_client, monkeypatch):
    c, model = make_client([AIMessage(content="x")])
    monkeypatch.setattr(type(model), "_generate", _rate_limited)
    events = chat(c, "hello")
    assert events[-1]["type"] == "done" and events[-1]["provider"] == "offline-fallback"
    assert "AI model is unavailable" in reply_of(events)


def test_provider_rate_limit_with_a_broken_fallback_gets_a_clear_message(make_client, monkeypatch):
    c, model = make_client([AIMessage(content="x")])
    monkeypatch.setattr(type(model), "_generate", _rate_limited)

    async def broken(*a, **k):
        raise RuntimeError("offline path down too")

    monkeypatch.setattr(c.app.state.container.turns.offline, "handle", broken)
    events = chat(c, "hello")
    assert events[-1]["type"] == "error" and "busy" in events[-1]["message"] and events[-1]["retryable"]


def test_offline_mode_answers_how_to_lose_weight_and_healthy_weight(auth_client):
    auth_client.put("/api/v1/profile", json=PROFILE)
    events = chat(auth_client, "how can I lose weight?")
    assert "modest deficit" in reply_of(events)
    events = chat(auth_client, "is this the right weight for me?")
    assert "healthy" in reply_of(events).lower() or "kg" in reply_of(events)
