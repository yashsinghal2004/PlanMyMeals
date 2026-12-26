from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    FoodItem,
    GoalType,
    Macros,
    MealType,
    Sex,
)
from planmymeals.models.chat import ChatIn, ChatOut  # noqa: F401 - re-exported for the v1 router

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class Credentials(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105


class ProfileIn(BaseModel):
    age: int | None = Field(default=None, ge=10, le=100)
    sex: Sex | None = None
    weight_kg: float | None = Field(default=None, ge=30, le=300)
    height_cm: float | None = Field(default=None, ge=120, le=230)
    activity_level: ActivityLevel | None = None
    goal_type: GoalType | None = None
    goal_weight_kg: float | None = Field(default=None, ge=30, le=300)
    diet: Diet | None = None
    allergies: list[Allergen] | None = None


class MealLogIn(BaseModel):
    food_id: str
    servings: float = Field(default=1.0, ge=0.1, le=20)
    meal_type: MealType
    day: date | None = None


class MealEditIn(BaseModel):
    servings: float | None = Field(default=None, ge=0.1, le=20)
    food_id: str | None = None
    meal_type: MealType | None = None


class FeedbackIn(BaseModel):
    rating: Literal["up", "down"]
    reason: Literal["wrong_food", "wrong_amount", "not_saved", "confusing", "other"] | None = None


class FoodOut(BaseModel):
    id: str
    name: str
    serving: str
    category: str
    diet: Diet
    allergens: list[Allergen]
    macros: Macros
    match: float | None = None
    # Provenance, so a client never has to read an empty allergen list as "safe". Values are always per serving.
    serving_g: float | None = None
    serving_basis: Literal["per_serving"] = "per_serving"
    source: str = "bundled sample values (uncited)"
    verification: Literal["sample", "verified"] = "sample"
    allergen_status: Literal["declared", "unknown"] = Field(
        "declared", description='"declared": the source lists these (possibly none). "unknown": nothing can be assumed'
    )

    @classmethod
    def of(cls, food: FoodItem, match: float | None = None) -> FoodOut:
        return cls(
            id=food.id,
            name=food.name,
            serving=food.serving,
            category=food.category,
            diet=food.diet,
            allergens=sorted(food.allergens),
            macros=food.macros,
            match=match,
            serving_g=food.serving_g,
            source=food.source,
            verification="verified" if food.verified else "sample",
            allergen_status="declared" if food.allergens_known else "unknown",
        )
