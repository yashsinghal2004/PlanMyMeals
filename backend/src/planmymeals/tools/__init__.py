"""Tool registry. One module per group; the agent binds `ALL_TOOLS` and dispatches through `TOOLS_BY_NAME`."""

from __future__ import annotations

from planmymeals.tools.foods import compare_foods, food_info, suggest_foods
from planmymeals.tools.knowledge import nutrition_knowledge
from planmymeals.tools.memory import forget, remember_dislikes, show_memory
from planmymeals.tools.planning import make_meal_plan
from planmymeals.tools.profile import get_profile, get_targets, update_profile
from planmymeals.tools.tracking import correct_log, get_progress, log_meal, undo_last_log

ALL_TOOLS = [
    get_profile,
    update_profile,
    get_targets,
    make_meal_plan,
    log_meal,
    get_progress,
    undo_last_log,
    correct_log,
    food_info,
    compare_foods,
    suggest_foods,
    nutrition_knowledge,
    remember_dislikes,
    show_memory,
    forget,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
TOOL_LABELS = {
    "get_profile": "Reading your profile",
    "update_profile": "Saving your profile",
    "get_targets": "Calculating your targets",
    "make_meal_plan": "Building your meal plan",
    "log_meal": "Logging your meal",
    "get_progress": "Checking your progress",
    "undo_last_log": "Removing the last entry",
    "correct_log": "Correcting the entry",
    "food_info": "Looking up the food",
    "compare_foods": "Comparing foods",
    "suggest_foods": "Finding suggestions",
    "nutrition_knowledge": "Checking vetted guidance",
    "remember_dislikes": "Saving your preferences",
    "show_memory": "Recalling what I know",
    "forget": "Forgetting saved items",
}
# Tools that change data the dashboard shows, so the UI can refresh its views after the turn.
MUTATING = frozenset(
    {"update_profile", "make_meal_plan", "log_meal", "undo_last_log", "correct_log", "remember_dislikes", "forget"}
)
# First data-changing tool of a new chat -> a more useful sidebar title than the first message.
TITLE_BY_TOOL = {
    "make_meal_plan": "Meal plan",
    "log_meal": "Food log",
    "update_profile": "Profile setup",
    "get_progress": "Today's progress",
    "get_targets": "Daily targets",
    "suggest_foods": "Food ideas",
    "food_info": "Food facts",
    "compare_foods": "Food comparison",
}
