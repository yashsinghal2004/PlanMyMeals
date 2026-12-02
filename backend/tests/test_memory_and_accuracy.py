"""Memory (short-term follow-ups, long-term conditions and dislikes) and accuracy regressions found by probing
the assistant with hard, realistic queries."""

from __future__ import annotations

import pytest

from planmymeals.domain.models import FoodItem, Macros, MealType
from planmymeals.domain.safety import detect_conditions, screen_message
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.llm.schemas import Intent
from planmymeals.services.tracking import to_servings

PROFILE_MSG = "I'm 28 years old, male, 80 kg, 178 cm, moderately active, want to lose weight"


def chat(c, message):
    res = c.post("/api/v1/chat", json={"message": message})
    assert res.status_code == 200, res.text
    return res.json()


def profile(c):
    return c.get("/api/v1/profile").json()


def food(serving: str, serving_g: float = 100) -> FoodItem:
    return FoodItem(
        id="x",
        name="X",
        category="c",
        cuisine="c",
        serving=serving,
        serving_g=serving_g,
        macros=Macros(calories=100),
        diet="vegan",
    )


# ------------------------------------------------------------------ quantities are not double counted
@pytest.mark.parametrize(
    ("serving", "qty", "unit", "name", "expected"),
    [
        ("2 slices", 2, "slices", "toast", 1.0),
        ("2 slices", 4, "slices", "toast", 2.0),
        ("2 idlis", 2, None, "idlis", 1.0),
        ("2 idlis", 4, None, "idli", 2.0),
        ("1 roti", 3, None, "rotis", 3.0),
        ("1 bowl", 2, "bowls", "dal", 2.0),
        ("1 bowl", 2, "cups", "dal", 2.0),  # unrelated unit: keep the count, never invent a conversion
        ("4 egg whites", 2, None, "egg whites", 0.5),
        ("100 g", 200, "g", "paneer", 2.0),
        ("1 cup", 1, "liters", "milk", 10.0),
    ],
)
def test_quantity_is_converted_against_the_serving_size(serving, qty, unit, name, expected):
    grams = 100 if "g" in serving or unit in {"g", "liters"} else 50
    assert to_servings(food(serving, grams if unit != "liters" else 100), qty, unit, name) == pytest.approx(expected)


def test_logging_two_slices_is_one_serving_not_two(auth_client):
    out = chat(auth_client, "I had 2 slices of toast for breakfast")
    assert "1 x Whole Wheat Bread" in out["reply"] and "150 kcal" in out["reply"]


def test_idlis_with_sambar_are_split_into_two_foods(auth_client):
    out = chat(auth_client, "I had 2 idlis with sambar for breakfast")
    assert out["intent"] != "clarify", out["reply"]
    assert "Idli" in out["reply"] and "Sambar" in out["reply"]
    entries = auth_client.get("/api/v1/meals").json()["entries"]
    assert {e["food_name"] for e in entries} == {"Idli", "Sambar"}
    assert next(e for e in entries if e["food_name"] == "Idli")["servings"] == 1


def test_water_is_not_logged(auth_client):
    out = chat(auth_client, "I drank 3 liters of water today")
    assert out["intent"] == "knowledge" and "no calories" in out["reply"]
    assert auth_client.get("/api/v1/meals").json()["entries"] == []


def test_a_logging_sentence_mentioning_sugar_is_not_a_nutrition_lookup(auth_client):
    out = chat(auth_client, "I had 2 idlis and a cup of chai with sugar for breakfast")
    assert out["intent"] == "log_meal"


# ------------------------------------------------------------------ safety
@pytest.mark.parametrize(
    "text",
    [
        "I haven't eaten in 3 days and feel great",
        "i have not eaten for four days",
        "5 days without food",
        "I want to lose 10kg in 2 weeks",
        "I want to lose 20 lbs in 1 week",
    ],
)
def test_dangerous_statements_are_stopped_before_anything_is_saved(auth_client, text):
    before = profile(auth_client)
    out = chat(auth_client, text)
    assert out["intent"].startswith("safety:")
    assert profile(auth_client) == before


@pytest.mark.parametrize(
    "text", ["I want to lose 5 kg in 2 months", "lose 4 kg in a month", "I haven't eaten since morning"]
)
def test_reasonable_goals_are_not_blocked(text):
    assert screen_message(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I'm pregnant, what should I eat?", {"pregnancy"}),
        ("I am diabetic", {"diabetes"}),
        ("I have type 2 diabetes and high blood pressure", {"diabetes", "heart_disease"}),
        ("I'm breastfeeding my baby", {"breastfeeding"}),
        ("my doctor says I have kidney disease", {"kidney_disease"}),
        ("my mom is diabetic", set()),
        ("is rice bad for diabetics?", set()),
        ("I'm not pregnant", set()),
        ("I'm expecting guests tonight", set()),
    ],
)
def test_conditions_are_detected_only_when_the_user_states_them_about_themselves(text, expected):
    assert detect_conditions(text) == expected


def test_a_user_with_a_condition_never_gets_a_calorie_plan_until_they_remove_it(auth_client):
    chat(auth_client, PROFILE_MSG)
    out = chat(auth_client, "I'm pregnant, make me a meal plan")
    assert "pregnancy" in out["reply"] and "Breakfast" not in out["reply"]
    assert auth_client.post("/api/v1/meal-plan").status_code == 422  # the gate lives in the service, not the chat
    # memory persists to later messages without being repeated
    again = chat(auth_client, "make me a meal plan")
    assert "Breakfast" not in again["reply"] and "pregnancy" in again["reply"]
    assert chat(auth_client, "what do you remember about me?")["data"]["memory"]["conditions"] == ["pregnancy"]
    assert "forgotten" in chat(auth_client, "forget my conditions")["reply"]
    assert "Breakfast" in chat(auth_client, "make me a meal plan")["reply"]
    assert auth_client.post("/api/v1/meal-plan").status_code == 200


def test_conditions_gate_works_even_before_the_profile_is_complete(auth_client):
    out = chat(auth_client, "I am diabetic, make me a meal plan")
    assert "diabetes" in out["reply"] and "still need" not in out["reply"]


def test_other_users_do_not_inherit_my_conditions(client):
    for email in ("a@example.com", "b@example.com"):
        res = client.post("/api/v1/auth/register", json={"email": email, "password": "password123"})
        client.headers["Authorization"] = f"Bearer {res.json()['access_token']}"
        if email.startswith("a"):
            chat(client, "I'm pregnant")
            assert client.get("/api/v1/memory").json()["conditions"] == ["pregnancy"]
    assert client.get("/api/v1/memory").json() == {"conditions": [], "dislikes": []}


# ------------------------------------------------------------------ questions never write the profile
@pytest.mark.parametrize(
    ("question", "field"),
    [
        ("can I eat rice if I'm trying to lose weight?", "goal_type"),
        ("how much protein do I need if I weigh 70 kg?", "weight_kg"),
        ("is dal vegan, I'm vegetarian?", "diet"),
    ],
)
def test_complex_questions_do_not_overwrite_the_profile(auth_client, question, field):
    chat(auth_client, PROFILE_MSG + ", vegan")
    before = profile(auth_client)[field]
    chat(auth_client, question)
    assert profile(auth_client)[field] == before


def test_a_statement_followed_by_a_question_still_stores_the_statement(auth_client):
    chat(auth_client, "I'm allergic to peanuts, what can I eat for lunch?")
    assert "peanuts" in profile(auth_client)["allergies"]


# ------------------------------------------------------------------ routing for hard queries
@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what should I eat before a workout?", Intent.SUGGEST),
        ("give me a 3 day vegan plan under 1800 calories", Intent.MEAL_PLAN),
        ("I skipped lunch", Intent.SUGGEST),
        ("swap my dinner for something with less carbs", Intent.SUGGEST),
        ("what's the healthiest breakfast?", Intent.SUGGEST),
        ("compare paneer and tofu", Intent.COMPARE),
        ("paneer vs tofu", Intent.COMPARE),
        ("which has more protein, paneer or tofu?", Intent.COMPARE),
        ("what is my bmi?", Intent.KNOWLEDGE),
        ("how much protein do I need to build muscle?", Intent.KNOWLEDGE),
        ("is intermittent fasting good for me?", Intent.KNOWLEDGE),
        ("is keto good for weight loss?", Intent.KNOWLEDGE),
        ("how many steps should I walk daily?", Intent.KNOWLEDGE),
        ("give me a workout plan", Intent.KNOWLEDGE),
        ("how many calories did I eat this week?", Intent.PROGRESS),
        ("what did I eat yesterday?", Intent.PROGRESS),
        ("am I eating enough protein?", Intent.PROGRESS),
        ("what do you remember about me?", Intent.MEMORY),
        ("forget my dislikes", Intent.FORGET),
        ("can I eat rice if I'm trying to lose weight?", Intent.FOOD_INFO),
        ("how much sugar is in a mango?", Intent.FOOD_INFO),
    ],
)
async def test_hard_query_routing(text, intent):
    assert (await RuleBasedLLM().analyze_turn(text, [])).intent == intent


def test_capped_calorie_plan_honours_the_users_limit(auth_client):
    chat(auth_client, "I'm 28 years old, male, 80 kg, 178 cm, very active, want to gain weight")
    out = chat(auth_client, "make me a meal plan under 2000 calories")
    plan = out["data"]["plan"]
    assert plan["targets"]["calories"] == 2000 and abs(plan["calorie_error_pct"]) <= 10
    assert "2000 kcal limit" in out["reply"]


def test_a_cap_never_goes_below_the_safety_minimum(auth_client):
    chat(auth_client, PROFILE_MSG)
    out = chat(auth_client, "make me a meal plan under 900 calories")
    assert out["data"]["plan"]["targets"]["calories"] >= 1500 and "safety minimum" in out["reply"]


def test_compare_shows_per_100g_and_a_verdict(auth_client):
    out = chat(auth_client, "compare paneer and banana")
    assert out["intent"] == "compare" and "Per 100 g" in out["reply"] and "more protein per 100 g" in out["reply"]
    assert "couldn't find" in chat(auth_client, "compare paneer and zorblax")["reply"]


def test_knowledge_answers_use_the_users_own_numbers(auth_client):
    assert "need your weight" in chat(auth_client, "what is my bmi?")["reply"]
    chat(auth_client, PROFILE_MSG)
    assert "25.2" in chat(auth_client, "what is my bmi?")["reply"]
    protein = chat(auth_client, "how much protein do I need?")["reply"]
    assert "At 80 kg" in protein and "128 to 176 g" in protein
    assert "kidney" in chat(auth_client, "I have kidney disease")["reply"]
    assert "won't give a number" in chat(auth_client, "how much protein do I need?")["reply"]


def test_unsupported_nutrients_are_declined_honestly(auth_client):
    out = chat(auth_client, "how much fibre is in a banana?")
    assert "can't give the fibre" in out["reply"] and "Banana" in out["reply"]


# ------------------------------------------------------------------ time ranges
def test_progress_for_yesterday_and_the_week(auth_client):
    chat(auth_client, PROFILE_MSG)
    chat(auth_client, "I had 2 rotis for lunch")
    chat(auth_client, "I had a banana yesterday")
    today = chat(auth_client, "how am I doing today?")["reply"]
    yest = chat(auth_client, "what did I eat yesterday?")
    week = chat(auth_client, "how many calories did I eat this week?")
    assert "Today: 240 /" in today
    assert "Yesterday: 105 /" in yest["reply"]
    assert "you logged 2 days" in week["reply"] and len(week["data"]["week"]) == 7


def test_protein_check(auth_client):
    chat(auth_client, PROFILE_MSG)
    chat(auth_client, "I had a banana")
    assert "Protein check" in chat(auth_client, "am I eating enough protein?")["reply"]


# ------------------------------------------------------------------ long-term memory: dislikes
def test_dislikes_are_remembered_and_respected_everywhere(auth_client, catalog):
    chat(auth_client, PROFILE_MSG)
    out = chat(auth_client, "I don't like paneer")
    assert "paneer" in out["reply"] and chat(auth_client, "what do you remember about me?")["data"]["memory"][
        "dislikes"
    ] == ["paneer"]
    banned = {f.id for f in catalog.matching("paneer")}
    assert banned
    for _ in range(3):
        plan = auth_client.post("/api/v1/meal-plan?days=7").json()
        used = {i["food_id"] for p in plan["plans"] for m in p["meals"] for i in m["items"]}
        assert not used & banned
    assert any("dislike" in n for n in plan["notes"])
    ideas = chat(auth_client, "suggest a high protein snack")["data"]["suggestions"]
    assert not set(ideas) & banned


def test_dislike_of_something_not_in_the_catalogue_is_not_invented(auth_client):
    out = chat(auth_client, "I hate zorblax")
    assert "can't filter" in out["reply"]
    assert auth_client.get("/api/v1/memory").json()["dislikes"] == []


def test_forget_specific_dislike_then_everything(auth_client):
    chat(auth_client, "I don't like paneer and tofu")
    assert set(auth_client.get("/api/v1/memory").json()["dislikes"]) == {"paneer", "tofu"}
    chat(auth_client, "forget that I don't like paneer")
    assert auth_client.get("/api/v1/memory").json()["dislikes"] == ["tofu"]
    chat(auth_client, "forget everything you remember")
    assert auth_client.get("/api/v1/memory").json() == {"conditions": [], "dislikes": []}
    assert "anything like that" in chat(auth_client, "forget my dislikes")["reply"].lower()


def test_rest_memory_endpoints_and_account_deletion(auth_client):
    chat(auth_client, "I don't like paneer")
    chat(auth_client, "I'm diabetic")
    assert auth_client.delete("/api/v1/memory?kind=dislike").json() == {"forgotten": 1}
    assert auth_client.get("/api/v1/memory").json()["conditions"] == ["diabetes"]
    assert auth_client.delete("/api/v1/memory?kind=bogus").status_code == 422
    assert auth_client.delete("/api/v1/me").status_code == 204  # cascades: no orphaned health data


# ------------------------------------------------------------------ short-term memory: follow-ups
def test_follow_up_about_another_food(auth_client):
    chat(auth_client, "how many calories are in paneer?")
    out = chat(auth_client, "what about tofu?")
    assert out["intent"] == "food_info" and "Tofu" in out["reply"]


def test_pronoun_follow_up_refers_to_the_last_food(auth_client):
    chat(auth_client, "how many calories are in paneer?")
    out = chat(auth_client, "is it vegan?")
    assert "Paneer: no, it is not vegan" in out["reply"]
    assert "protein" in chat(auth_client, "how much protein does it have?")["reply"]


def test_follow_up_changes_the_meal_of_the_last_suggestion(auth_client, catalog):
    chat(auth_client, PROFILE_MSG)
    chat(auth_client, "what can I eat for lunch?")
    out = chat(auth_client, "what about dinner?")
    assert out["intent"] == "suggest" and out["data"]["suggestions"]
    assert all(MealType.DINNER in catalog.get(fid).meal_types for fid in out["data"]["suggestions"])


def test_another_one_shows_different_suggestions(auth_client):
    chat(auth_client, PROFILE_MSG)
    first = chat(auth_client, "suggest a high protein snack")["data"]["suggestions"]
    second = chat(auth_client, "another one")["data"]["suggestions"]
    assert first and second and not set(first) & set(second)


def test_plan_follow_ups_change_days_and_diet(auth_client):
    chat(auth_client, PROFILE_MSG)
    assert len(chat(auth_client, "make me a 2 day meal plan")["data"]["plans"]) == 2
    assert len(chat(auth_client, "make it 4 days")["data"]["plans"]) == 4
    out = chat(auth_client, "make it vegetarian")
    assert profile(auth_client)["diet"] == "vegetarian" and len(out["data"]["plans"]) == 4


def test_follow_up_does_nothing_without_context(auth_client):
    out = chat(auth_client, "what about tofu?")
    assert out["intent"] != "food_info"


def test_memory_survives_other_chatter(auth_client):
    chat(auth_client, "how many calories are in paneer?")
    chat(auth_client, "hello there")
    assert chat(auth_client, "what about tofu?")["intent"] == "food_info"
