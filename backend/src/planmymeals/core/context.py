"""A code-built summary of the signed-in user's state, handed to the model at the start of every turn.

Why: the model answers far better ("what should I do next?") when it already knows the profile, the targets and
today's progress, and every figure in this summary comes from code, so the guardrail can treat it as verified.
The summary never contains anything the user did not give or the app did not compute.
"""

from __future__ import annotations

from planmymeals.core.scope import AgentDeps
from planmymeals.domain.nutrition import compute_targets


async def build_snapshot(user_id: str, deps: AgentDeps) -> str:
    profile = await deps.profiles.get(user_id)
    lines = []
    facts = [
        f"{profile.age} years old" if profile.age else None,
        str(profile.sex) if profile.sex else None,
        f"{profile.weight_kg:g} kg" if profile.weight_kg else None,
        f"{profile.height_cm:g} cm" if profile.height_cm else None,
        f"activity {profile.activity_level}" if profile.activity_level else None,
        f"goal {profile.goal_type}" if profile.goal_type else None,
        f"diet {profile.diet}",
        f"allergies: {', '.join(str(a) for a in profile.allergies)}" if profile.allergies else "no allergies on file",
    ]
    lines.append("Profile: " + ", ".join(f for f in facts if f))
    if not profile.is_complete:
        lines.append("Still missing for targets and plans: " + ", ".join(profile.missing_fields))
    else:
        t = compute_targets(profile)
        lines.append(f"Daily targets: {t.calories} kcal, protein {t.protein_g} g, carbs {t.carbs_g} g, fat {t.fat_g} g")
        day = await deps.tracking.day_summary(user_id, deps.tracking.clock().date(), t)
        eaten = day.totals
        left = day.remaining.calories if day.remaining else 0
        lines.append(
            f"Today so far: {eaten.calories:.0f} kcal eaten in {len(day.entries)} entries "
            f"(protein {eaten.protein_g:g} g, carbs {eaten.carbs_g:g} g, fat {eaten.fat_g:g} g); {left:.0f} kcal left"
        )
    memory = await deps.memory.snapshot(user_id)
    if memory["conditions"]:
        lines.append(
            "The user has told us about a health condition: do not build calorie plans; refer to their care team."
        )
    if memory["dislikes"]:
        lines.append("Foods the user dislikes: " + ", ".join(memory["dislikes"]))
    return "\n".join(lines)
