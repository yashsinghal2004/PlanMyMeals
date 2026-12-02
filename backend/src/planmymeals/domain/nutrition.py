"""Deterministic nutrition maths. Numbers shown to users never come from an LLM."""

from __future__ import annotations

from planmymeals.domain.models import (
    ACTIVITY_MULTIPLIER,
    GoalType,
    Profile,
    Sex,
    Targets,
)

MIN_CALORIES = {Sex.MALE: 1500, Sex.FEMALE: 1200}
MAX_DEFICIT_FRACTION = 0.20  # never cut more than 20% of TDEE
GOAL_DELTA = {GoalType.LOSE: -500, GoalType.MAINTAIN: 0, GoalType.GAIN: 300}
PROTEIN_G_PER_KG = {GoalType.LOSE: 1.8, GoalType.MAINTAIN: 1.2, GoalType.GAIN: 1.6}
FAT_CALORIE_FRACTION = 0.25


def compute_bmr(sex: Sex, weight_kg: float, height_cm: float, age: int) -> float:
    """Mifflin-St Jeor equation."""
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == Sex.MALE else base - 161


def compute_targets(profile: Profile) -> Targets:
    if not profile.is_complete:
        raise ValueError(f"profile incomplete: {profile.missing_fields}")
    assert profile.sex and profile.weight_kg and profile.height_cm  # for type-checkers
    assert profile.age and profile.activity_level and profile.goal_type

    bmr = compute_bmr(profile.sex, profile.weight_kg, profile.height_cm, profile.age)
    tdee = bmr * ACTIVITY_MULTIPLIER[profile.activity_level]
    calories = tdee + GOAL_DELTA[profile.goal_type]
    adjustments: list[str] = []

    if profile.goal_type == GoalType.LOSE and calories < tdee * (1 - MAX_DEFICIT_FRACTION):
        calories = tdee * (1 - MAX_DEFICIT_FRACTION)
        adjustments.append("Deficit capped at 20% of maintenance for a sustainable rate of loss.")
    floor = MIN_CALORIES[profile.sex]
    if calories < floor:
        calories = floor
        adjustments.append(f"Raised to the {floor} kcal safety minimum.")

    protein = PROTEIN_G_PER_KG[profile.goal_type] * profile.weight_kg
    protein = min(protein, 0.35 * calories / 4)  # never above 35% of energy
    fat = FAT_CALORIE_FRACTION * calories / 9
    carbs = max(0.0, (calories - 4 * protein - 9 * fat) / 4)

    return Targets(
        bmr=round(bmr),
        tdee=round(tdee),
        calories=round(calories),
        protein_g=round(protein),
        carbs_g=round(carbs),
        fat_g=round(fat),
        adjustments=adjustments,
    )
