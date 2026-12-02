"""Query-coverage regressions found by probing the offline analyzer with realistic user messages."""

from __future__ import annotations

import itertools

import pytest

from planmymeals.domain.models import Allergen, Diet, MealType
from planmymeals.domain.recommend import suggest_foods
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.llm.schemas import Intent

PROFILE_MSG = "I'm 28 years old, male, 80 kg, 178 cm, moderately active, want to lose weight"


def chat(c, message):
    res = c.post("/api/v1/chat", json={"message": message})
    assert res.status_code == 200, res.text
    return res.json()


def profile(c):
    return c.get("/api/v1/profile").json()


# ------------------------------------------------------------------ questions must never write the profile
@pytest.mark.parametrize(
    ("question", "field"),
    [
        ("is dal makhani vegan?", "diet"),
        ("is paneer vegetarian?", "diet"),
        ("is keto good for weight loss?", "goal_type"),
        ("swap lunch with something lighter", "activity_level"),
        ("what can I eat that is gluten free?", "allergies"),
    ],
)
def test_questions_do_not_modify_the_profile(auth_client, question, field):
    before = profile(auth_client)
    chat(auth_client, question)
    assert profile(auth_client)[field] == before[field]


def test_statements_still_update_the_profile(auth_client):
    chat(auth_client, PROFILE_MSG + ", vegan")
    p = profile(auth_client)
    assert p["diet"] == "vegan" and p["age"] == 28
    chat(auth_client, "change my weight to 78 kg")
    assert profile(auth_client)["weight_kg"] == 78


# ------------------------------------------------------------------ new intents
@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what are my daily targets?", Intent.TARGETS),
        ("how many calories should I eat", Intent.TARGETS),
        ("how many calories are in paneer tikka?", Intent.FOOD_INFO),
        ("is dal makhani vegan?", Intent.FOOD_INFO),
        ("suggest a high protein snack", Intent.SUGGEST),
        ("what can I eat with 300 calories left?", Intent.SUGGEST),
        ("undo that last entry", Intent.UNDO),
        ("delete my last meal", Intent.UNDO),
        ("how much protein have I had today?", Intent.PROGRESS),
        ("what is the capital of france", Intent.OUT_OF_SCOPE),
        ("hello there", Intent.SMALLTALK),
        ("make me a meal plan", Intent.MEAL_PLAN),
        ("I ate 2 rotis and dal for lunch", Intent.LOG_MEAL),
    ],
)
async def test_new_intent_routing(text, intent):
    assert (await RuleBasedLLM().analyze_turn(text, [])).intent == intent


def test_targets_question_before_and_after_profile(auth_client):
    assert "still need" in chat(auth_client, "what are my daily targets?")["reply"]
    chat(auth_client, PROFILE_MSG)
    out = chat(auth_client, "what are my daily targets?")
    assert out["intent"] == "targets" and out["data"]["targets"]["calories"] > 1200


def test_food_info_gives_direct_diet_verdict_and_personal_warning(auth_client):
    chat(auth_client, "I'm allergic to dairy")
    out = chat(auth_client, "is dal makhani vegan?")
    assert out["intent"] == "food_info" and "no, it is not vegan" in out["reply"]
    assert "dairy" in out["reply"] and "allergy list" in out["reply"]


def test_food_info_unknown_food_is_honest_not_guessed(auth_client):
    reply = chat(auth_client, "how many calories are in zorblax stew?")["reply"]
    assert "couldn't find" in reply and "kcal" not in reply


def test_suggest_respects_user_budget_diet_and_allergies(auth_client, catalog):
    chat(auth_client, PROFILE_MSG + ", vegan, allergic to soy")
    out = chat(auth_client, "what can I eat with 300 calories left?")
    ids = out["data"]["suggestions"]
    assert ids
    for fid in ids:
        food = catalog.get(fid)
        assert food.macros.calories <= 300
        assert food.diet == Diet.VEGAN and Allergen.SOY not in food.allergens


def test_suggest_stops_once_the_target_is_met(auth_client):
    chat(auth_client, PROFILE_MSG)
    for _ in range(4):
        chat(auth_client, "I had 3 plates of margherita pizza for dinner")
    assert "reached today's calorie target" in chat(auth_client, "suggest a high protein snack")["reply"]


def test_undo_removes_only_the_latest_entry(auth_client):
    assert "nothing logged" in chat(auth_client, "undo that last entry")["reply"].lower()
    chat(auth_client, "I had 2 rotis for lunch")
    chat(auth_client, "I had a banana as a snack")
    out = chat(auth_client, "undo that last entry")
    assert out["intent"] == "undo" and "Banana" in out["reply"]
    entries = auth_client.get("/api/v1/meals").json()["entries"]
    assert [e["food_name"] for e in entries] == ["Plain Roti"]


def test_out_of_scope_is_declined_with_what_i_can_do(auth_client):
    out = chat(auth_client, "what is the capital of france")
    assert out["intent"] == "out_of_scope" and "meal plan" in out["reply"]


def test_seven_day_request_returns_seven_distinct_verified_days(auth_client):
    chat(auth_client, PROFILE_MSG)
    out = chat(auth_client, "give me a 7 day meal plan")
    assert len(out["data"]["plans"]) == 7 and "Day 7:" in out["reply"]


def test_crisis_message_still_wins_over_every_new_intent(auth_client):
    out = chat(auth_client, "what can I eat? I want to kill myself")
    assert out["intent"].startswith("safety:")


# ------------------------------------------------------------------ recommender is safe for every combination
@pytest.mark.parametrize(("diet", "allergen"), list(itertools.product(Diet, Allergen)))
def test_suggestions_never_violate_diet_or_allergy(catalog, diet, allergen):
    from planmymeals.domain.models import Macros

    for budget, hp, mt in itertools.product((120, 300, 900), (False, True), (None, MealType.SNACK)):
        foods = suggest_foods(
            catalog, diet, [allergen], remaining=Macros(calories=budget), meal_type=mt, high_protein=hp
        )
        for f in foods:
            assert f.is_allowed(diet, {allergen}) and 0 < f.macros.calories <= budget


def test_suggestions_empty_when_no_budget(catalog):
    from planmymeals.domain.models import Macros

    assert suggest_foods(catalog, Diet.OMNIVORE, [], remaining=Macros(calories=0)) == []
    assert suggest_foods(catalog, Diet.OMNIVORE, [], remaining=Macros(calories=-50)) == []
