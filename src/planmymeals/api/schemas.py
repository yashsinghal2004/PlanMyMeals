from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    GoalType,
    Macros,
    MealType,
    Sex,
)

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class Credentials(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatOut(BaseModel):
    reply: str
    intent: str
    data: dict | None = None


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


class FoodOut(BaseModel):
    id: str
    name: str
    serving: str
    category: str
    diet: Diet
    allergens: list[Allergen]
    macros: Macros
    match: float | None = None
