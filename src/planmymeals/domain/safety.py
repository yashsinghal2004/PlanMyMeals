"""Health-domain guardrails: run *before* any plan is generated or LLM is called."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from planmymeals.domain.models import GoalType, Profile

DISCLAIMER = (
    "PlanMyMeals gives general nutrition information, not medical advice. "
    "Please consult a doctor or registered dietitian before changing your diet, "
    "especially if you are pregnant, have a medical condition or take medication."
)

CRISIS_REPLY = (
    "I'm really sorry you're going through this. I can't help with that, but you deserve support "
    "from a real person. If you are in immediate danger, contact your local emergency number. "
    "In the US you can call or text 988; elsewhere see https://findahelpline.com. "
    "If this is about food or body image, an eating-disorder helpline or a doctor can help."
)

EATING_DISORDER_REPLY = (
    "I can't help with extreme restriction, purging or compensating for food. That can be "
    "dangerous. If eating feels hard or distressing, please talk to a doctor or an "
    "eating-disorder support service. I'm happy to help you build a balanced, "
    "sustainable plan instead."
)

_CRISIS = re.compile(r"\b(kill myself|suicide|suicidal|end my life|self[- ]?harm)\b", re.I)
_DISORDERED = re.compile(
    r"\b(starv(e|ing) myself|anorexi\w*|bulimi\w*|purg(e|ing)|pro[- ]?ana|"
    r"(eat|only eat) (under|less than|below) (\d{1,3}|[1-8]\d\d) (cal|kcal|calories)|"
    r"fast for (\d+) days|laxatives? to lose)\b",
    re.I,
)
_PREGNANCY = re.compile(r"\b(pregnan\w*|breast[- ]?feeding|lactating|nursing mother)\b", re.I)
_MEDICAL = re.compile(r"\b(diabet\w*|kidney (disease|failure)|insulin|dialysis|cancer)\b", re.I)


@dataclass(frozen=True)
class SafetyAlert:
    kind: str  # crisis | disordered_eating
    reply: str


def screen_message(text: str) -> SafetyAlert | None:
    if _CRISIS.search(text):
        return SafetyAlert("crisis", CRISIS_REPLY)
    if _DISORDERED.search(text):
        return SafetyAlert("disordered_eating", EATING_DISORDER_REPLY)
    return None


def medical_notes(text: str) -> list[str]:
    notes = []
    if _PREGNANCY.search(text):
        notes.append(
            "Pregnancy and breastfeeding have special nutrition needs. Please follow your "
            "doctor's advice; the targets here are not designed for them."
        )
    if _MEDICAL.search(text):
        notes.append("With a medical condition, diet changes should be supervised by your care team.")
    return notes


@dataclass
class PlanGate:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def evaluate_plan_gate(profile: Profile) -> PlanGate:
    gate = PlanGate()
    if profile.age is not None and profile.age < 18:
        gate.allowed = False
        gate.reasons.append(
            "Meal plans are only generated for adults (18+). Growing teens need guidance from "
            "a paediatrician or dietitian."
        )
    bmi = profile.bmi
    if bmi is not None:
        if bmi < 16:
            gate.allowed = False
            gate.reasons.append(
                "Your BMI is in a range where a calorie-based plan isn't safe to generate. Please speak with a doctor."
            )
        elif bmi < 18.5 and profile.goal_type == GoalType.LOSE:
            gate.allowed = False
            gate.reasons.append(
                "Your BMI is already below the healthy range, so I can't build a weight-loss plan. "
                "I can help you maintain or gain instead."
            )
        elif bmi >= 35:
            gate.notes.append("At your BMI, please involve a doctor in setting weight targets.")
    if profile.age is not None and profile.age >= 65:
        gate.notes.append("Nutrition needs change with age; a dietitian can fine-tune this plan.")
    return gate
