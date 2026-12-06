from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    GoalType,
    MealType,
    Profile,
    Sex,
)
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.planner import build_plan, fit_portions, verify_plan
from planmymeals.llm.base import FallbackLLM, LLMError
from planmymeals.llm.openai_client import OpenAIClient
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.llm.schemas import Intent, MealProposal, PlanProposal

llm = RuleBasedLLM()


# ------------------------------------------------------------------ rule-based analyzer
async def test_extracts_full_profile_in_one_message():
    a = await llm.analyze_turn(
        "I'm 28 years old, male, 80 kg, 178 cm, moderately active, want to lose weight, "
        "vegetarian and allergic to peanuts",
        [],
    )
    p = a.profile
    assert a.intent == Intent.PROFILE_UPDATE
    assert (p.age, p.sex, p.weight_kg, p.height_cm) == (28, Sex.MALE, 80, 178)
    assert p.activity_level == ActivityLevel.MODERATE
    assert p.goal_type == GoalType.LOSE and p.diet == Diet.VEGETARIAN
    assert p.allergies == [Allergen.PEANUTS]


async def test_goal_weight_is_not_confused_with_weight():
    a = await llm.analyze_turn("I weigh 82 kg and my goal weight is 75 kg", [])
    assert a.profile.weight_kg == 82 and a.profile.goal_weight_kg == 75


async def test_imperial_units():
    a = await llm.analyze_turn("I'm 5 ft 10 and 176 lbs", [])
    assert a.profile.height_cm == pytest.approx(177.8, abs=0.1)
    assert a.profile.weight_kg == pytest.approx(79.8, abs=0.1)


async def test_non_veg_is_not_vegetarian():
    assert (await llm.analyze_turn("I'm non-veg", [])).profile.diet == Diet.OMNIVORE


@pytest.mark.parametrize(
    "text,intent",
    [
        ("make me a meal plan", Intent.MEAL_PLAN),
        ("what should I eat today?", Intent.MEAL_PLAN),
        ("how am I doing today", Intent.PROGRESS),
        ("help", Intent.HELP),
        ("hello there", Intent.SMALLTALK),
        ("I had 2 rotis and dal for lunch", Intent.LOG_MEAL),
    ],
)
async def test_intent_routing(text, intent):
    assert (await llm.analyze_turn(text, [])).intent == intent


async def test_meal_item_parsing():
    a = await llm.analyze_turn("I had 2 rotis, a bowl of dal and 200g paneer for dinner", [])
    got = [(i.name, i.quantity, i.unit, i.meal_type) for i in a.meal_items]
    assert got == [
        ("rotis", 2, None, MealType.DINNER),
        ("dal", 1, "bowl", MealType.DINNER),
        ("paneer", 200, "g", MealType.DINNER),
    ]


# ------------------------------------------------------------------ resilience
class _Boom:
    name = "boom"

    async def analyze_turn(self, *a, **k):
        raise LLMError("provider down")

    async def propose_meals(self, *a, **k):
        raise TimeoutError


async def test_fallback_llm_degrades_instead_of_failing():
    resilient = FallbackLLM(_Boom(), RuleBasedLLM())
    a = await resilient.analyze_turn("make me a meal plan", [])
    assert a.intent == Intent.MEAL_PLAN and resilient.fallback_count == 1


async def test_openai_client_maps_refusal_to_llm_error():
    client = OpenAIClient("sk-test", "gpt-test", 5, 0)

    async def fake_parse(**_):
        msg = SimpleNamespace(parsed=None, refusal="no")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=fake_parse)))
    with pytest.raises(LLMError):
        await client.analyze_turn("hi", [])


async def test_openai_client_returns_parsed_output():
    from planmymeals.llm.schemas import TurnAnalysis

    client = OpenAIClient("sk-test", "gpt-test", 5, 0)
    expected = TurnAnalysis(intent=Intent.HELP)

    async def fake_parse(**kwargs):
        assert kwargs["response_format"] is TurnAnalysis and kwargs["temperature"] == 0
        assert "<user_message>" in kwargs["messages"][1]["content"]
        msg = SimpleNamespace(parsed=expected, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=fake_parse)))
    assert await client.analyze_turn("help", []) == expected


# ------------------------------------------------------------------ planner
def test_fit_portions_hits_target(catalog):
    foods = [catalog.get("f001"), catalog.get("f031"), catalog.get("f039")]
    servings = fit_portions(foods, 600)
    total = sum(f.macros.calories * s for f, s in zip(foods, servings, strict=True))
    assert abs(total - 600) / 600 < 0.05
    assert all(0.5 <= s <= 3.0 and s % 0.25 == 0 for s in servings)


PROFILES = [
    Profile(
        age=a,
        sex=sx,
        weight_kg=w,
        height_cm=h,
        activity_level=ActivityLevel.MODERATE,
        goal_type=g,
        diet=d,
        allergies=list(al),
    )
    for (a, sx, w, h), g, d, al in itertools.product(
        [(25, Sex.MALE, 80, 178), (35, Sex.FEMALE, 62, 163)],
        [GoalType.LOSE, GoalType.GAIN],
        [Diet.OMNIVORE, Diet.VEGETARIAN, Diet.VEGAN],
        [(), (Allergen.GLUTEN, Allergen.SOY), (Allergen.NUTS, Allergen.PEANUTS, Allergen.DAIRY)],
    )
]


@pytest.mark.parametrize("profile", PROFILES)
def test_algorithmic_plans_never_violate_constraints(catalog, profile):
    plan = build_plan(profile, compute_targets(profile), catalog, seed=7)
    assert plan.meals
    assert verify_plan(plan, profile.diet, profile.allergies, catalog) == []
    assert abs(plan.calorie_error_pct) <= 12


def test_llm_proposal_cannot_smuggle_in_unsafe_foods(catalog, adult_profile):
    profile = adult_profile.model_copy(update={"diet": Diet.VEGAN, "allergies": [Allergen.PEANUTS]})
    chicken = next(f.id for f in catalog if f.name == "Chicken Curry")  # not vegan
    pb_toast = next(f.id for f in catalog if f.name == "Peanut Butter Toast")  # peanut
    safe = next(f.id for f in catalog if f.name == "Idli")
    plan = build_plan(
        profile,
        compute_targets(profile),
        catalog,
        seed=1,
        proposal={MealType.BREAKFAST: [chicken, pb_toast, safe, "does-not-exist"]},
    )
    breakfast = next(m for m in plan.meals if m.meal_type == MealType.BREAKFAST)
    ids = [i.food_id for i in breakfast.items]
    assert safe in ids and chicken not in ids and pb_toast not in ids and "does-not-exist" not in ids
    assert verify_plan(plan, profile.diet, profile.allergies, catalog) == []


def test_verifier_detects_tampered_plan(catalog, adult_profile):
    plan = build_plan(adult_profile, compute_targets(adult_profile), catalog, seed=3)
    plan.meals[0].items[0].food_id = "f013"  # an egg
    assert verify_plan(plan, Diet.VEGAN, [Allergen.EGG], catalog)


def test_proposal_marks_source(catalog, adult_profile):
    ids = {
        MealType.BREAKFAST: ["f004"],
        MealType.LUNCH: ["f031", "f039"],
        MealType.DINNER: ["f033", "f001"],
        MealType.SNACK: ["f078"],
    }
    plan = build_plan(adult_profile, compute_targets(adult_profile), catalog, seed=1, proposal=ids)
    assert plan.source == "llm"
    assert build_plan(adult_profile, compute_targets(adult_profile), catalog, seed=1).source == "algorithm"


def test_plan_is_reproducible_for_same_seed(catalog, adult_profile):
    t = compute_targets(adult_profile)
    a = build_plan(adult_profile, t, catalog, seed=42)
    b = build_plan(adult_profile, t, catalog, seed=42)
    assert a == b
    assert PlanProposal(meals=[MealProposal(meal_type=MealType.LUNCH, food_ids=[])])


async def test_quantity_words_do_not_eat_the_first_letter_of_foods():
    """Regression: "some almonds" once parsed as "lmonds" because "a" matched as a quantity."""
    a = await llm.analyze_turn("I had avocado toast, an apple & some almonds for a snack", [])
    assert [i.name for i in a.meal_items] == ["avocado toast", "apple", "almonds"]
    assert all(i.meal_type == MealType.SNACK for i in a.meal_items)


async def test_half_a_bowl_of():
    a = await llm.analyze_turn("I ate half a bowl of rice for lunch", [])
    (item,) = a.meal_items
    assert (item.name, item.quantity, item.unit) == ("rice", 0.5, "bowl")


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what is my name", Intent.MEMORY),
        ("what are my details?", Intent.MEMORY),
        ("show my profile", Intent.MEMORY),
        ("what else can u do?", Intent.HELP),
        ("how can you help me", Intent.HELP),
        ("what do you remember about me", Intent.MEMORY),
    ],
)
async def test_profile_and_capability_questions_are_understood(text, intent):
    assert (await RuleBasedLLM().analyze_turn(text, [])).intent == intent


async def test_bare_slot_answers_fill_activity_and_goal():
    a = await RuleBasedLLM().analyze_turn("light and want to reduce very minimal weight", [])
    assert a.profile.activity_level == ActivityLevel.LIGHT
    assert a.profile.goal_type == GoalType.LOSE
    assert a.intent == Intent.PROFILE_UPDATE


async def test_light_food_requests_do_not_set_activity():
    a = await RuleBasedLLM().analyze_turn("suggest something light", [])
    assert a.profile.activity_level is None


async def test_json_mode_client_parses_fenced_json_and_rejects_garbage():
    from planmymeals.llm.schemas import TurnAnalysis

    def reply(content):
        msg = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    client = OpenAIClient(
        "k", "x-ai/grok-4.1-fast:free", 5, 0, base_url="https://openrouter.ai/api/v1", native_structured_outputs=False
    )
    answers = iter([reply('```json\n{"intent": "help"}\n```'), reply("sorry, I cannot do that")])

    async def create(**kwargs):
        assert kwargs["response_format"] == {"type": "json_object"}
        return next(answers)

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ok = await client.analyze_turn("what can you do", [])
    assert isinstance(ok, TurnAnalysis) and ok.intent == Intent.HELP
    with pytest.raises(LLMError):
        await client.analyze_turn("hello", [])
