"""Core domain types. Pure data + validation; no I/O, no framework imports."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StrEnum(str, Enum):  # noqa: UP042 - py3.10 compatible
    def __str__(self) -> str:
        return str(self.value)


class Sex(StrEnum):
    MALE = "male"
    FEMALE = "female"


class ActivityLevel(StrEnum):
    SEDENTARY = "sedentary"
    LIGHT = "light"
    MODERATE = "moderate"
    VERY_ACTIVE = "very_active"
    EXTRA_ACTIVE = "extra_active"


ACTIVITY_MULTIPLIER: dict[ActivityLevel, float] = {
    ActivityLevel.SEDENTARY: 1.2,
    ActivityLevel.LIGHT: 1.375,
    ActivityLevel.MODERATE: 1.55,
    ActivityLevel.VERY_ACTIVE: 1.725,
    ActivityLevel.EXTRA_ACTIVE: 1.9,
}


class GoalType(StrEnum):
    LOSE = "lose"
    MAINTAIN = "maintain"
    GAIN = "gain"


class Diet(StrEnum):
    OMNIVORE = "omnivore"
    VEGETARIAN = "vegetarian"
    VEGAN = "vegan"


# Which food diet labels each user diet may eat.
ALLOWED_FOOD_DIETS: dict[Diet, frozenset[Diet]] = {
    Diet.OMNIVORE: frozenset({Diet.OMNIVORE, Diet.VEGETARIAN, Diet.VEGAN}),
    Diet.VEGETARIAN: frozenset({Diet.VEGETARIAN, Diet.VEGAN}),
    Diet.VEGAN: frozenset({Diet.VEGAN}),
}


class Allergen(StrEnum):
    GLUTEN = "gluten"
    DAIRY = "dairy"
    NUTS = "nuts"
    PEANUTS = "peanuts"
    SOY = "soy"
    EGG = "egg"
    FISH = "fish"
    SHELLFISH = "shellfish"
    SESAME = "sesame"


class MealType(StrEnum):
    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    DINNER = "dinner"
    SNACK = "snack"


class Macros(BaseModel):
    """Nutrient amounts. Used for foods (per serving), logs and totals."""

    calories: float = 0.0
    protein_g: float = 0.0
    carbs_g: float = 0.0
    fat_g: float = 0.0

    def __add__(self, other: Macros) -> Macros:
        return Macros(
            calories=self.calories + other.calories,
            protein_g=self.protein_g + other.protein_g,
            carbs_g=self.carbs_g + other.carbs_g,
            fat_g=self.fat_g + other.fat_g,
        )

    def scaled(self, factor: float) -> Macros:
        return Macros(
            calories=self.calories * factor,
            protein_g=self.protein_g * factor,
            carbs_g=self.carbs_g * factor,
            fat_g=self.fat_g * factor,
        )

    def rounded(self) -> Macros:
        return Macros(
            calories=round(self.calories),
            protein_g=round(self.protein_g, 1),
            carbs_g=round(self.carbs_g, 1),
            fat_g=round(self.fat_g, 1),
        )


class FoodItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    aliases: tuple[str, ...] = ()
    category: str
    cuisine: str
    serving: str
    serving_g: float
    macros: Macros
    diet: Diet
    allergens: frozenset[Allergen] = frozenset()
    meal_types: frozenset[MealType] = frozenset()
    # Provenance. The bundled catalogue is unverified sample data; imported rows state their own.
    source: str = "bundled sample values (uncited)"
    verified: bool = False  # True only when a named source was checked for this row
    allergens_known: bool = True  # False: the source says nothing, so absence cannot be assumed

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    def is_allowed(self, diet: Diet, allergies: frozenset[Allergen] | set[Allergen]) -> bool:
        if allergies and not self.allergens_known:  # unknown is not "none": keep it away from anyone with allergies
            return False
        return self.diet in ALLOWED_FOOD_DIETS[diet] and not (self.allergens & set(allergies))


class Profile(BaseModel):
    """User profile. Ranges are enforced here, so LLM-extracted values are never trusted."""

    age: int | None = Field(default=None, ge=10, le=100)
    sex: Sex | None = None
    weight_kg: float | None = Field(default=None, ge=30, le=300)
    height_cm: float | None = Field(default=None, ge=120, le=230)
    activity_level: ActivityLevel | None = None
    goal_type: GoalType | None = None
    goal_weight_kg: float | None = Field(default=None, ge=30, le=300)
    diet: Diet = Diet.OMNIVORE
    allergies: list[Allergen] = Field(default_factory=list)

    @property
    def missing_fields(self) -> list[str]:
        return [f for f in REQUIRED_PROFILE_FIELDS if getattr(self, f) is None]

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields

    @property
    def bmi(self) -> float | None:
        if self.weight_kg and self.height_cm:
            return self.weight_kg / (self.height_cm / 100) ** 2
        return None


REQUIRED_PROFILE_FIELDS: tuple[str, ...] = (
    "age",
    "sex",
    "weight_kg",
    "height_cm",
    "activity_level",
    "goal_type",
)

FIELD_LABELS: dict[str, str] = {
    "age": "your age",
    "sex": "your sex (male/female)",
    "weight_kg": "your weight (kg)",
    "height_cm": "your height (cm)",
    "activity_level": "your activity level (sedentary, light, moderate, very active)",
    "goal_type": "your goal (lose, maintain or gain weight)",
}


def merge_profile(current: Profile, updates: dict[str, object]) -> tuple[Profile, dict[str, str]]:
    """Apply updates one field at a time; invalid values are rejected, never silently stored."""
    data = current.model_dump()
    rejected: dict[str, str] = {}
    for key, value in updates.items():
        if value is None or key not in Profile.model_fields:
            continue
        if key == "allergies":
            value = sorted({*data.get("allergies", []), *value})  # type: ignore[misc]
        try:
            candidate = Profile.model_validate({**data, key: value})
        except ValidationError as exc:
            rejected[key] = exc.errors()[0]["msg"]
            continue
        data = candidate.model_dump()
    return Profile.model_validate(data), rejected


class Targets(BaseModel):
    bmr: int
    tdee: int
    calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    adjustments: list[str] = Field(default_factory=list)


# --- Meal logging -----------------------------------------------------------


class MealItemIn(BaseModel):
    """A food mention parsed from free text (before it is matched to the catalogue)."""

    name: str
    quantity: float | None = None
    unit: str | None = None
    meal_type: MealType | None = None


class ResolvedItem(BaseModel):
    food: FoodItem
    servings: float
    meal_type: MealType

    @property
    def macros(self) -> Macros:
        return self.food.macros.scaled(self.servings)


class AmbiguousItem(BaseModel):
    query: str
    options: list[FoodItem]
    servings: float
    meal_type: MealType
    quantity: float | None = None  # what the user said ("2 idlis"), converted once they choose an option
    unit: str | None = None


# --- Meal plans -------------------------------------------------------------


class PlanItem(BaseModel):
    food_id: str
    name: str
    serving: str
    servings: float
    macros: Macros


class PlanMeal(BaseModel):
    meal_type: MealType
    items: list[PlanItem]
    totals: Macros


class MealPlan(BaseModel):
    targets: Targets
    meals: list[PlanMeal]
    totals: Macros
    calorie_error_pct: float
    source: str  # "llm" | "algorithm"
    notes: list[str] = Field(default_factory=list)
