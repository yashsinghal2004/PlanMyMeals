"""Schemas the LLM must fill in (OpenAI structured outputs). Deliberately free of range
constraints, since strict JSON-schema mode is restrictive; ranges are enforced afterwards in
`domain.models.Profile`, so model output is always treated as untrusted input."""

from __future__ import annotations

from pydantic import BaseModel, Field

from planmymeals.domain.knowledge import Topic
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
    TARGETS = "targets"  # "what are my daily targets?"
    FOOD_INFO = "food_info"  # "how many calories in paneer tikka?", "is dal makhani vegan?"
    SUGGEST = "suggest"  # "what can I eat with 300 kcal left?", "a high protein snack"
    UNDO = "undo"  # "undo that last entry"
    COMPARE = "compare"  # "paneer or tofu, which has more protein?"
    KNOWLEDGE = "knowledge"  # BMI, protein needs, fasting/keto/detox, hydration, exercise (vetted answers)
    MEMORY = "memory"  # "what do you remember about me?"
    FORGET = "forget"  # "forget my dislikes", "I'm not diabetic anymore"
    OUT_OF_SCOPE = "out_of_scope"  # not about this user's nutrition: say so, don't guess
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


class Period(StrEnum):
    TODAY = "today"
    YESTERDAY = "yesterday"
    WEEK = "week"


class TurnAnalysis(BaseModel):
    intent: Intent
    profile: ProfileExtract = Field(default_factory=ProfileExtract)
    meal_items: list[MealItemExtract] = Field(default_factory=list)
    query: str | None = None  # food_info/compare: the (first) food the user asks about
    query2: str | None = None  # compare: the second food
    topic: Topic | None = None  # knowledge: which vetted topic
    period: Period = Period.TODAY  # progress: today / yesterday / the last 7 days
    max_kcal: float | None = None  # meal_plan: the user's own daily calorie limit ("under 1800 calories")
    dislikes: list[str] = Field(default_factory=list)  # foods the user says they dislike or won't eat
    forget: str | None = None  # forget: "dislikes", "conditions", "all", or a specific item
    budget_kcal: float | None = None  # suggest: calories the user says they have left/want to stay under
    high_protein: bool = False  # suggest: user wants a protein-rich option
    low_carb: bool = False  # suggest: user wants fewer carbs ("swap dinner for something with less carbs")
    meal_type: MealType | None = None  # suggest: which meal, if stated


class MealProposal(BaseModel):
    meal_type: MealType
    food_ids: list[str]


class PlanProposal(BaseModel):
    meals: list[MealProposal]
