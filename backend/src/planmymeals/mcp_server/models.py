"""Typed tool inputs/outputs. FastMCP turns these into JSON Schemas (`inputSchema` / `outputSchema`)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from planmymeals.api.schemas import FoodOut
from planmymeals.domain.models import MealType, Profile
from planmymeals.services.tracking import DaySummary


class FoodMention(BaseModel):
    name: str = Field(min_length=1, max_length=100, description='Food as the user said it, e.g. "paneer tikka"')
    quantity: float | None = Field(default=None, gt=0, le=5000, description="Amount, e.g. 2 or 150")
    unit: str | None = Field(default=None, max_length=20, description='"g", "ml", "kg", "tbsp", "tsp" or a count word')
    meal_type: MealType | None = Field(default=None, description="Omit to infer from the time of day")


class FoodHit(FoodOut):
    safe_for_profile: bool = Field(description="False if it breaks the user's diet or contains one of their allergens")
    warnings: list[str] = []


class FoodSearchResult(BaseModel):
    query: str
    results: list[FoodHit]
    hidden_unsafe: int = Field(0, description="Matches withheld because they conflict with the user's diet/allergies")


class ProfileResult(BaseModel):
    profile: Profile
    missing_fields: list[str] = Field(description="Needed before targets or a plan can be computed")
    rejected: dict[str, str] = Field(default_factory=dict, description="Fields that failed validation, with reasons")


class Clarification(BaseModel):
    query: str
    servings: float
    meal_type: MealType
    options: list[FoodOut] = Field(description="Ask the user which one, then call log_food with the chosen id")


class LoggedItem(BaseModel):
    log_id: int
    food_id: str
    food_name: str
    servings: float
    meal_type: MealType


class LogResult(BaseModel):
    logged: list[LoggedItem]
    needs_clarification: list[Clarification]
    not_found: list[str]
    today: DaySummary | None = None


class PlanResult(BaseModel):
    status: Literal["ok", "blocked", "incomplete_profile"]
    plan: dict | None = Field(default=None, description="Day 1")
    plans: list[dict] = Field(default=[], description="All requested days, in order")
    notes: list[str] = []
    blocked_reasons: list[str] = Field(default=[], description="Safety reasons. Relay them; never work around them.")
    missing_fields: list[str] = []
    disclaimer: str | None = None


class LatestPlan(BaseModel):
    plan: dict | None = None
    plans: list[dict] = []


class HistoryDay(BaseModel):
    date: date
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float


class History(BaseModel):
    days: list[HistoryDay]


class CoachReply(BaseModel):
    reply: str
    intent: str
    data: dict | None = None


class Deleted(BaseModel):
    deleted: bool
