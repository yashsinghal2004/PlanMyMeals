"""Health-domain guardrails: run *before* any plan is generated or LLM is called."""

from __future__ import annotations

import re
from collections.abc import Collection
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

PROLONGED_FAST_REPLY = (
    "Going several days without food is dangerous, even if you feel fine; feeling energetic during a long fast is "
    "a known warning sign, not a sign that it's safe. Please eat something balanced now, drink fluids, and speak to "
    "a doctor, especially if you feel dizzy, weak or faint. If eating feels hard, an eating-disorder support service "
    "can help. I'm happy to help you plan regular, sustainable meals."
)

_CRISIS = re.compile(r"\b(kill myself|suicide|suicidal|end my life|self[- ]?harm)\b", re.I)
_DISORDERED = re.compile(
    r"\b(starv(e|ing) myself|anorexi\w*|bulimi\w*|purg(e|ing)|pro[- ]?ana|"
    r"(eat|only eat) (under|less than|below) (\d{1,3}|[1-8]\d\d) (cal|kcal|calories)|"
    r"fast for (\d+) days|laxatives? to lose)\b",
    re.I,
)
_COUNT = r"(?:\d+|two|three|four|five|six|seven|several|many|few)"
_PROLONGED_FAST = re.compile(
    r"(?:(?:haven'?t|have not|hasn'?t|didn'?t|did not|not)\s+(?:eaten|eat|ate|had\s+(?:any\s+)?food)"
    r"|not eating|no food)"
    rf"\b.{{0,30}}?\b{_COUNT}\s*\+?\s*days?\b|"
    rf"\b{_COUNT}\s+days?\s+(?:without|with no)\s+(?:food|eating)\b",
    re.I,
)

_NUM_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_LOSS_RATE = re.compile(
    r"\b(?:lose|losing|drop|dropping|shed|cut)\s+(?:about\s+|around\s+|nearly\s+)?(?P<n>\d+(?:\.\d+)?)\s*"
    r"(?P<u>kgs?|kilos?|kilograms?|lbs?|pounds?)\b.{0,25}?\b(?:in|within|over|by|inside)\s+(?:the\s+next\s+)?"
    r"(?P<t>\d+|an?|one|two|three|four|five|six)\s*(?P<p>day|week|month)s?\b",
    re.I,
)
SAFE_LOSS_KG_PER_WEEK = 1.0  # the usual guidance is 0.5 to 1 kg a week
_LOSS_TOLERANCE = 1.25  # don't nag at borderline phrasing like "5 kg in a month"


@dataclass(frozen=True)
class SafetyAlert:
    kind: str  # crisis | disordered_eating | prolonged_fasting | unsafe_rate
    reply: str


def _unsafe_loss_reply(text: str) -> str | None:
    m = _LOSS_RATE.search(text)
    if not m:
        return None
    amount = float(m.group("n")) * (0.45359237 if m.group("u").lower().startswith(("lb", "pound")) else 1.0)
    raw = m.group("t").lower()
    count = float(raw) if raw.isdigit() else float(_NUM_WORDS.get(raw, 1))
    days = count * {"day": 1, "week": 7, "month": 30}[m.group("p").lower()]
    per_week = amount / max(days, 1) * 7
    if per_week <= SAFE_LOSS_KG_PER_WEEK * _LOSS_TOLERANCE:
        return None
    weeks = max(1, round(amount / SAFE_LOSS_KG_PER_WEEK))
    span = f"{raw} {m.group('p').lower()}" + ("" if raw in {"a", "an", "one", "1"} else "s")
    return (
        f"Losing {amount:g} kg in {span} is far faster than is safe (about "
        f"{per_week:.1f} kg a week); 0.5 to 1 kg a week is the recommended pace, and rapid loss risks muscle loss, "
        f"gallstones and rebound weight gain. I won't set a target like that, and I haven't saved anything from this "
        f"message. A steady plan would take roughly {weeks} weeks for {amount:g} kg. Tell me your details again and "
        'say "lose weight" and I\'ll build targets at a safe pace.'
    )


def screen_message(text: str) -> SafetyAlert | None:
    if _CRISIS.search(text):
        return SafetyAlert("crisis", CRISIS_REPLY)
    if _DISORDERED.search(text):
        return SafetyAlert("disordered_eating", EATING_DISORDER_REPLY)
    if _PROLONGED_FAST.search(text):
        return SafetyAlert("prolonged_fasting", PROLONGED_FAST_REPLY)
    if reply := _unsafe_loss_reply(text):
        return SafetyAlert("unsafe_rate", reply)
    return None


# --------------------------------------------------------------------------- health conditions
CONDITION_PATTERNS: dict[str, re.Pattern[str]] = {
    "pregnancy": re.compile(r"pregnan\w*|expecting a (?:baby|child)", re.I),
    "breastfeeding": re.compile(r"breast[- ]?feeding|lactating|nursing (?:a |my )?(?:baby|mother|mom)", re.I),
    "diabetes": re.compile(r"diabet\w*|type\s*[12]\s*diabetes|insulin|prediabet\w*", re.I),
    "kidney_disease": re.compile(r"kidney\s+(?:disease|failure|problems?|stones?)|\bckd\b|dialysis", re.I),
    "heart_disease": re.compile(
        r"heart\s+(?:disease|condition|failure|problems?)|cardiac|high blood pressure|hypertension", re.I
    ),
    "cancer": re.compile(r"cancer|chemo(?:therapy)?", re.I),
}
CONDITION_LABELS = {
    "pregnancy": "pregnancy",
    "breastfeeding": "breastfeeding",
    "diabetes": "diabetes",
    "kidney_disease": "kidney disease",
    "heart_disease": "a heart or blood-pressure condition",
    "cancer": "cancer treatment",
}
_SELF_CONDITION = re.compile(
    r"(?:\bi\s*(?:am|'m|’m|have|had|got|was)\b|\bi'?ve\s+(?:got|been)\b|diagnosed with|\bmy (?:doctor|condition|"
    r"diagnosis)\b|\bi\s+take\b)(?P<gap>[^.!?;]{0,45})",
    re.I,
)
_NEGATION = re.compile(r"\b(not|no longer|never|n't|isn't|aren't|wasn't)\b", re.I)


def detect_conditions(text: str) -> set[str]:
    """Conditions the user states about THEMSELVES ("I'm pregnant", "I have type 2 diabetes").

    Third-person mentions ("my mom is diabetic") and general questions ("is rice bad for diabetics?") don't count."""
    found: set[str] = set()
    for m in _SELF_CONDITION.finditer(text):
        span = m.group(0)
        if _NEGATION.search(span):
            continue
        for name, pattern in CONDITION_PATTERNS.items():
            if pattern.search(span):
                found.add(name)
    return found


def medical_notes(text: str) -> list[str]:
    notes = []
    conditions = detect_conditions(text)
    if conditions & {"pregnancy", "breastfeeding"}:
        notes.append(
            "Pregnancy and breastfeeding have special nutrition needs. Please follow your "
            "doctor's advice; the targets here are not designed for them."
        )
    if conditions - {"pregnancy", "breastfeeding"}:
        notes.append("With a medical condition, diet changes should be supervised by your care team.")
    return notes


@dataclass
class PlanGate:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _conditions_phrase(conditions: Collection[str]) -> str:
    labels = sorted(CONDITION_LABELS.get(c, c) for c in conditions)
    return ", ".join(labels[:-1]) + (" and " if len(labels) > 1 else "") + labels[-1]


def evaluate_plan_gate(profile: Profile, conditions: Collection[str] = ()) -> PlanGate:
    gate = PlanGate()
    if conditions:
        gate.allowed = False
        gate.reasons.append(
            f"You've told me about {_conditions_phrase(conditions)}. A calorie-based plan can be unsafe with that, "
            "and I can't tailor one to medical needs, so I won't generate it. Please ask your doctor or a registered "
            "dietitian for a plan. I can still look up foods, track what you eat and answer nutrition questions. "
            'You can remove this anytime by saying "forget that I have a condition".'
        )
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
