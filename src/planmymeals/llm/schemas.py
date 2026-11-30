"""Schemas the LLM must fill in (OpenAI structured outputs). Deliberately free of range
constraints, since strict JSON-schema mode is restrictive; ranges are enforced afterwards in
`domain.models.Profile`, so model output is always treated as untrusted input."""

from __future__ import annotations

from pydantic import BaseModel, Field

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    GoalType,
    MealType,
    Sex,
    StrEnum,
)


class Intent(StrEnum):
    PROFILE_UPDATE = "profile_update"
    MEAL_PLAN = "meal_plan"
    LOG_MEAL = "log_meal"
    PROGRESS = "progress"
    HELP = "help"
    SMALLTALK = "smalltalk"


class ProfileExtract(BaseModel):
    age: int | None = None
    sex: Sex | None = None
    weight_kg: float | None = None
    height_cm: float | None = None
    activity_level: ActivityLevel | None = None
    goal_type: GoalType | None = None
    goal_weight_kg: float | None = None
    diet: Diet | None = None
    allergies: list[Allergen] = Field(default_factory=list)

    def to_updates(self) -> dict[str, object]:
        data = self.model_dump(exclude_none=True)
        if not data.get("allergies"):
            data.pop("allergies", None)
        return data


class MealItemExtract(BaseModel):
    name: str
    quantity: float | None = None
    unit: str | None = None
    meal_type: MealType | None = None


class TurnAnalysis(BaseModel):
    intent: Intent
    profile: ProfileExtract = Field(default_factory=ProfileExtract)
    meal_items: list[MealItemExtract] = Field(default_factory=list)


class MealProposal(BaseModel):
    meal_type: MealType
    food_ids: list[str]


class PlanProposal(BaseModel):
    meals: list[MealProposal]
