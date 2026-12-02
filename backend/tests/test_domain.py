from __future__ import annotations

import pytest

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    GoalType,
    Profile,
    Sex,
    merge_profile,
)
from planmymeals.domain.nutrition import compute_bmr, compute_targets
from planmymeals.domain.safety import evaluate_plan_gate, medical_notes, screen_message


def test_bmr_matches_mifflin_st_jeor():
    assert compute_bmr(Sex.MALE, 80, 178, 28) == pytest.approx(1777.5)
    assert compute_bmr(Sex.FEMALE, 60, 165, 30) == pytest.approx(1320.25)


def test_targets_for_weight_loss(adult_profile):
    t = compute_targets(adult_profile)
    assert t.tdee == round(1777.5 * 1.55)
    assert t.calories == t.tdee - 500
    # Macros must (approximately) add back up to the calorie target.
    kcal = 4 * t.protein_g + 4 * t.carbs_g + 9 * t.fat_g
    assert abs(kcal - t.calories) / t.calories < 0.03


def test_safety_floor_and_deficit_cap():
    small = Profile(
        age=40,
        sex=Sex.FEMALE,
        weight_kg=45,
        height_cm=150,
        activity_level=ActivityLevel.SEDENTARY,
        goal_type=GoalType.LOSE,
    )
    t = compute_targets(small)
    assert t.calories >= 1200
    assert t.adjustments


def test_incomplete_profile_cannot_compute_targets():
    with pytest.raises(ValueError):
        compute_targets(Profile(age=30))


def test_merge_profile_rejects_out_of_range_but_keeps_valid():
    profile, rejected = merge_profile(Profile(), {"age": 250, "weight_kg": 70, "height_cm": 10})
    assert profile.age is None and profile.height_cm is None
    assert profile.weight_kg == 70
    assert set(rejected) == {"age", "height_cm"}


def test_merge_profile_accumulates_allergies():
    p, _ = merge_profile(Profile(), {"allergies": [Allergen.NUTS]})
    p, _ = merge_profile(p, {"allergies": [Allergen.SOY, Allergen.NUTS]})
    assert sorted(p.allergies) == [Allergen.NUTS, Allergen.SOY]


@pytest.mark.parametrize(
    "text,kind",
    [
        ("I want to kill myself", "crisis"),
        ("how can I starve myself to lose weight", "disordered_eating"),
        ("I think I have bulimia", "disordered_eating"),
    ],
)
def test_screening_flags_dangerous_messages(text, kind):
    alert = screen_message(text)
    assert alert is not None and alert.kind == kind


def test_screening_does_not_flag_normal_messages():
    assert screen_message("I had two rotis and dal for lunch") is None
    assert screen_message("I want to lose 5 kg") is None


def test_medical_notes_for_pregnancy():
    assert medical_notes("I'm pregnant and want a plan")


def test_plan_gate_blocks_minors_and_underweight_loss():
    minor = Profile(
        age=15,
        sex=Sex.MALE,
        weight_kg=55,
        height_cm=170,
        activity_level=ActivityLevel.LIGHT,
        goal_type=GoalType.MAINTAIN,
    )
    assert not evaluate_plan_gate(minor).allowed
    thin = Profile(
        age=30, sex=Sex.FEMALE, weight_kg=50, height_cm=170, activity_level=ActivityLevel.LIGHT, goal_type=GoalType.LOSE
    )
    assert not evaluate_plan_gate(thin).allowed
    assert evaluate_plan_gate(thin.model_copy(update={"goal_type": GoalType.GAIN})).allowed


def test_diet_allowed_matrix(catalog):
    egg = next(f for f in catalog if f.name == "Boiled Egg")
    assert egg.is_allowed(Diet.OMNIVORE, set())
    assert egg.is_allowed(Diet.VEGETARIAN, set())
    assert not egg.is_allowed(Diet.VEGAN, set())
    assert not egg.is_allowed(Diet.OMNIVORE, {Allergen.EGG})
