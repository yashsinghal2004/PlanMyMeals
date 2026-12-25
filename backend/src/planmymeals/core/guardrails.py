"""Code-level guardrails around the model.

* `prepare_turn` runs BEFORE the model: crisis / disordered-eating screening and long-term memory of health
  conditions are decided by code (`domain.safety`), never by a prompt.
* `judge_reply` runs AFTER the model. Every calorie or macro figure in the reply must be traceable to a tool result,
  the code-built state summary, an earlier (already verified) reply, or the user's own words. If not, the model gets ONE
  chance to repair its answer; if it still fails, a safe fallback is shown. A tool refusal always overrides the model.

Verified facts reach the user as *cards* (the tools' own code-built text), shown next to the model's short message
instead of being pasted into it, so nothing is duplicated and nothing depends on the model repeating numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from planmymeals.domain.safety import detect_conditions, medical_notes, screen_message

# A calorie or gram amount. Per-body-weight ratios ("1.6 g/kg", "30 kcal/lb") are guidance rates, not amounts: skipped.
_FIGURE = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(kcal|cal|calories|g|grams?)\b(?!\s*/\s*(?:kg|kilo|lbs?|pound))", re.I
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
TOLERANCE = 1.0  # displayed values are rounded

# "I've logged it" is only allowed when something was in fact written during this turn.
_SAVE_CLAIM = re.compile(
    r"\bi(?:'ve| have)?\s+(?:now\s+|just\s+|already\s+)?"
    r"(?:logged|added|saved|recorded|removed|deleted|updated|corrected)\b"
    r"|\b(?:has|have) been (?:logged|added|saved|recorded|removed|deleted|updated|corrected)\b"
    r"|^(?:done[!,.]?\s+)?(?:logged|added|saved|removed)\b",
    re.I,
)
NOT_SAVED_REPLY = "Nothing was saved from that message. Tell me what you ate, or check Today's log."

NO_GUESS_REPLY = (
    "I don't have a verified figure for that, so I won't guess one. I can look up your daily targets, a food's "
    "nutrition or today's progress, or build a meal plan. Just ask."
)
REPAIR_NOTE = (
    "[internal check] Your last answer contained figures that are not in your tools' results or the user state "
    "summary: {figures}. Answer again for the same user message: call the right tool (get_targets, make_meal_plan, "
    "food_info, get_progress...) for any number you need, or give general guidance with NO calorie or gram figures. "
    "Do not mention this check."
)


@dataclass
class TurnPlan:
    """What code decided before the model runs."""

    refusal: str | None = None  # a complete safe reply: the model is not called
    intent: str = ""
    conditions: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)


def prepare_turn(message: str) -> TurnPlan:
    alert = screen_message(message)
    if alert:
        return TurnPlan(refusal=alert.reply, intent=f"safety:{alert.kind}")
    return TurnPlan(conditions=detect_conditions(message), notes=medical_notes(message))


def _numbers(text: str) -> list[float]:
    out = []
    for raw in _NUMBER.findall(text):
        try:
            out.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def unverified_figures(answer: str, sources: list[str]) -> list[str]:
    """Calorie/macro figures in `answer` that match no number in `sources`."""
    known = [n for s in sources for n in _numbers(s)]
    bad = []
    for m in _FIGURE.finditer(answer):
        value = float(m.group(1).replace(",", ""))
        if not any(abs(value - k) <= max(TOLERANCE, k * 0.01) for k in known):
            bad.append(m.group(0))
    return bad


@dataclass(frozen=True)
class ToolDisplay:
    """The code-produced text of one tool result."""

    text: str
    refused: bool = False
    show: bool = True  # False for read-only context tools: the model needs the data, the user does not


@dataclass(frozen=True)
class Verdict:
    reply: str = ""
    bad: list[str] = field(default_factory=list)
    repair: str | None = None  # set -> ask the model once more with this note instead of replying
    false_claim: bool = False  # the model said it saved something when nothing was written


def judge_reply(
    answer: str,
    sources: list[str],
    results: list[ToolDisplay],
    notes: list[str],
    *,
    can_repair: bool,
    saved: bool = True,
) -> Verdict:
    refusals = list(dict.fromkeys(r.text for r in results if r.refused and r.text))
    bad: list[str] = []
    false_claim = not saved and not refusals and bool(_SAVE_CLAIM.search(answer.strip()))
    if false_claim:
        reply = NOT_SAVED_REPLY
    elif refusals:  # the model must never contradict a refusal (e.g. "here's your plan!")
        reply = "\n\n".join(refusals)
    else:
        bad = unverified_figures(answer, sources)
        if bad:
            if can_repair:
                return Verdict(bad=bad, repair=REPAIR_NOTE.format(figures=", ".join(bad[:5])))
            reply = NO_GUESS_REPLY
        else:
            reply = answer.strip()
            if not reply and any(r.show for r in results):
                reply = "Here you go."
    for note in notes:
        if note not in reply:
            reply += f"\n\nNote: {note}"
    return Verdict(reply=reply.strip(), bad=bad, false_claim=false_claim)
