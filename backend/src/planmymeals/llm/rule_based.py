"""Offline analyzer: regex/heuristic implementation of the LLM port.

Used (a) as the automatic fallback when OpenAI is unavailable, (b) so the app runs with no API
key, and (c) to make the test-suite deterministic. It is intentionally conservative."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TypeVar

from planmymeals.domain.knowledge import Topic
from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    FoodItem,
    GoalType,
    MealType,
    Sex,
    Targets,
)
from planmymeals.domain.safety import detect_conditions
from planmymeals.llm.schemas import (
    Intent,
    MealItemExtract,
    MealProposal,
    Period,
    PlanProposal,
    ProfileExtract,
    TurnAnalysis,
)

T = TypeVar("T")
_I = re.IGNORECASE
_LB_TO_KG = 0.45359237

_GOAL_CTX = re.compile(r"(target|goal|reach|get to|down to|up to|aim)[^\d.]{0,25}$", _I)

_ACTIVITY: list[tuple[ActivityLevel, re.Pattern[str]]] = [
    (ActivityLevel.EXTRA_ACTIVE, re.compile(r"extra active|extremely active|physical (job|labou?r)", _I)),
    (ActivityLevel.VERY_ACTIVE, re.compile(r"very active|intense (workout|training|exercise)|athlete|train daily", _I)),
    (ActivityLevel.MODERATE, re.compile(r"moderate(ly)?( active)?|exercise 3|workout 3|gym 3|3-5 (days|times)", _I)),
    (
        ActivityLevel.LIGHT,
        re.compile(
            r"\blightly( active)?\b|\blight (active|exercise|activity|workouts?)\b|exercise 1|walk daily|"
            # a bare answer to "what's your activity level?": "light", "I'm light", "light and want to lose weight"
            r"(?:^|[.,;]|\band\b)\s*light\b(?!\s+(?:meal|snack|food|breakfast|lunch|dinner|dessert))|"
            r"\b(?:activity|active)(?: level)?\s*(?:is|:)?\s*light\b",
            _I,
        ),
    ),
    (ActivityLevel.SEDENTARY, re.compile(r"sedentary|desk job|little (or no )?exercise|inactive", _I)),
]

_GOALS: list[tuple[GoalType, re.Pattern[str]]] = [
    (
        GoalType.LOSE,
        re.compile(
            r"\b(lose|losing|loss|cutting|cut|slim|shed|fat loss|weight loss|leaner|lean down)\b|"
            r"\b(?:reduc\w*|lower|drop|decrease|trim|burn)\b[^.!?]{0,30}\b(?:weight|fat|belly)\b",
            _I,
        ),
    ),
    (GoalType.GAIN, re.compile(r"\b(gain|gaining|bulk|bulking|build muscle|muscle gain)\b", _I)),
    (GoalType.MAINTAIN, re.compile(r"\b(maintain|maintaining|maintenance|stay (the same|healthy))\b", _I)),
]

_ALLERGY_TRIGGER = re.compile(r"allerg|intoleran|avoid|can'?t (eat|have)|cannot (eat|have)|-free|\bfree\b|without", _I)
_ALLERGENS: dict[Allergen, re.Pattern[str]] = {
    Allergen.GLUTEN: re.compile(r"gluten|celiac|coeliac|wheat", _I),
    Allergen.DAIRY: re.compile(r"dairy|lactose|milk", _I),
    Allergen.PEANUTS: re.compile(r"peanut", _I),
    Allergen.NUTS: re.compile(r"\bnuts?\b|tree nut|almond|cashew|walnut", _I),
    Allergen.SOY: re.compile(r"\bsoy", _I),
    Allergen.EGG: re.compile(r"\beggs?\b", _I),
    Allergen.FISH: re.compile(r"\bfish\b", _I),
    Allergen.SHELLFISH: re.compile(r"shellfish|prawn|shrimp|crab", _I),
    Allergen.SESAME: re.compile(r"sesame", _I),
}

_QUESTION_START = re.compile(
    r"^\s*(is|are|was|does|do|did|can|could|should|will|would|what|whats|what's|which|how|why|when|where)\b", _I
)
_SELF_STATEMENT = re.compile(r"\bi\s*(am|'m|’m|weigh|want|have been|follow)\b|\bmy (weight|height|age|goal) is\b", _I)
_CLAUSE_SPLIT = re.compile(
    r"[!?;]+|\.+(?=\s|$)|,\s*(?=(?:what|how|can|could|should|is|are|do|does|which|when|will|would|any)\b)", _I
)


def _statement_text(text: str) -> str:
    """Only the clauses that are statements about the user. "can I eat rice if I'm trying to lose weight?" is a
    question about rice, not a new goal, so it must never write the profile."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(text) if c.strip()]
    return ". ".join(c for c in clauses if not _QUESTION_START.search(c))


_TOPICS: list[tuple[Topic, re.Pattern[str]]] = [
    (Topic.BMI, re.compile(r"\bbmi\b|body mass index", _I)),
    (
        Topic.HEALTHY_WEIGHT,
        re.compile(
            r"\b(?:right|ideal|healthy|good|normal|correct|proper) (?:body )?weight\b|\bam i (?:over|under)weight\b", _I
        ),
    ),
    (
        Topic.WEIGHT_LOSS,
        re.compile(
            r"\bhow (?:can|do|should|could|would|to) (?:i |we )?(?:lose|loose|reduce|burn|cut|drop)\b"
            r".*\b(?:weight|fat|belly|kilos?)\b|"
            r"\bwhat (?:can|should|do) i do to (?:lose|loose|reduce|burn)\b|"
            r"\b(?:weight|fat)[- ]loss (?:tips|advice|guide)\b|"
            r"\btips (?:to|for) (?:lose|loose|losing|loosing) (?:weight|fat)\b",
            _I,
        ),
    ),
    (
        Topic.PROTEIN_NEED,
        re.compile(
            r"how much protein (?:do|should|must|can) i (?:need|eat|get|take|consume|have)\b(?!.*\b(?:today|so far|left)\b)|"
            r"\bprotein (?:requirements?|needs?)\b|how (?:many )?grams? of protein",
            _I,
        ),
    ),
    (
        Topic.INTERMITTENT_FASTING,
        re.compile(r"intermittent fasting|\bfasting\b|\b16\s*:\s*8\b|\bomad\b|time[- ]restricted eating", _I),
    ),
    (Topic.KETO, re.compile(r"\bketo(?:genic)?\b|\batkins\b|low[- ]carb diet", _I)),
    (Topic.DETOX, re.compile(r"\bdetox\w*|juice cleanse|\bcleanse\b", _I)),
    (
        Topic.HYDRATION,
        re.compile(
            r"how much water (?:should|do|must) i|\bwater intake\b|\bhydrat\w+|how many (?:liters|litres|glasses) of water",
            _I,
        ),
    ),
    (
        Topic.EXERCISE,
        re.compile(
            r"\b(?:workout|exercise|gym|training|cardio|running|fitness)\s+(?:plan|routine|program|schedule)\b|"
            r"how many steps|\bsteps (?:a|per|each) day\b|\bdaily steps\b|how (?:often|much) (?:should i|to) "
            r"(?:exercise|work ?out|train|run|walk)\b|which exercises?",
            _I,
        ),
    ),
]
_MEMORY = re.compile(
    r"what(?:'s| is| are) my (?:details|profile|info|information|stats|data|name)\b|\bwho am i\b|"
    r"\b(?:show|view|see|tell me)\b.{0,15}\bmy (?:profile|details|info|information|stats)\b|\bmy (?:profile|details)\b|"
    r"what (?:do|did) you (?:remember|know|store|have) (?:about|on) me|what (?:have|did) i (?:told|tell) you|"
    r"\b(?:show|list|see)\b.{0,20}\b(?:what you (?:remember|know)|my (?:saved |stored )?(?:preferences|dislikes|conditions|data))\b|"
    r"\bmy (?:saved |stored )?(?:preferences|dislikes)\b(?!.*\b(?:are|is)\b)",
    _I,
)
_FORGET = re.compile(
    r"\b(?:forget|clear|reset|erase|remove)\b.{0,30}\b(dislikes?|conditions?|preferences?|everything|all (?:of )?(?:it|that)|"
    r"what i (?:told|said)|diabet\w*|pregnan\w*|kidney|cancer|heart|the fact)\b|"
    r"\bforget (?:that )?i (?:don'?t|do not) (?:like|eat|want)\b|"
    r"\bi(?:'m| am) not (?:diabetic|pregnant)\b|\bi (?:no longer|don'?t) have (?:diabetes|kidney|cancer)\b",
    _I,
)
_FORGET_ITEM = re.compile(
    r"\bforget (?:that )?i (?:don'?t|do not) (?:like|eat|want)\s+(?P<x>[a-z][a-z \-']+?)\s*[.!?]*$", _I
)
_DISLIKE = re.compile(
    r"\bi\s*(?:really\s+)?(?:don'?t|do not|dont|never)\s+(?:really\s+)?(?:like|eat|want|enjoy|fancy)\s+(?P<x>[a-z][a-z ,\-']+?)"
    r"(?=\s*(?:[.!?;]|$|\bbut\b|\bso\b|\bplease\b|\bin my\b|\bfor\b))|"
    r"\bi\s+(?:hate|dislike|can'?t stand|cannot stand)\s+(?P<y>[a-z][a-z ,\-']+?)(?=\s*(?:[.!?;]|$|\bbut\b|\bso\b|\bplease\b))|"
    r"\b(?:no|exclude|skip)\s+(?P<z>[a-z][a-z ,\-']+?)\s+(?:please|in my (?:plan|meals?))\b",
    _I,
)
_VEG_SIGNAL = re.compile(
    r"\b(?:don'?t|do not|never) eat (?:any )?(?:meat|non[- ]?veg|chicken or fish)\b|\bno meat\b", _I
)
_PRE_POST_WORKOUT = re.compile(
    r"\b(?:before|after|pre|post)[- ]?(?:a |my |the )?(?:workout|work-out|gym|run|exercise|training|session|walk)\b", _I
)
_SKIPPED = re.compile(
    r"\bi\s*(?:skipped|missed|haven'?t had|have not had|didn'?t (?:have|eat))\b.{0,15}\b(?P<m>breakfast|lunch|dinner|snack)\b",
    _I,
)
_ANY_MEAL = re.compile(r"\b(breakfast|brunch|lunch|dinner|supper|snacks?)\b", _I)
_COMPARE = [
    re.compile(
        r"\bcompare\s+(?P<a>[a-z][a-z \-']+?)\s+(?:and|with|to|vs\.?|versus|against)\s+(?P<b>[a-z][a-z \-']+?)\s*[?.!]*$",
        _I,
    ),
    re.compile(r"(?P<a>[a-z][a-z \-']+?)\s+(?:vs\.?|versus)\s+(?P<b>[a-z][a-z \-']+?)\s*[?.!]*$", _I),
    re.compile(
        r"\bwhich\s+(?:one\s+)?(?:has|is|have|gives|contains)\s+(?:more|less|higher|lower|better|healthier)\b[a-z ]*?,?\s*"
        r"(?P<a>[a-z][a-z \-']+?)\s+or\s+(?P<b>[a-z][a-z \-']+?)\s*[?.!]*$",
        _I,
    ),
    re.compile(
        r"\b(?:is|are)\s+(?P<a>[a-z][a-z \-']+?)\s+(?:better|healthier|higher|lower|more filling)\b.{0,20}?\b(?:than|vs\.?|compared to)\s+"
        r"(?P<b>[a-z][a-z \-']+?)\s*[?.!]*$",
        _I,
    ),
    re.compile(r"\bdifference between\s+(?P<a>[a-z][a-z \-']+?)\s+and\s+(?P<b>[a-z][a-z \-']+?)\s*[?.!]*$", _I),
]
_COMPARE_TAIL = re.compile(
    r"\s+(?:protein|calories|kcal|carbs?|fat|nutrition|macros|for weight loss|nutritionally)$", _I
)
_PERIOD_WEEK = re.compile(
    r"\b(?:this|past|last|over the)\s+(?:week|7 days|seven days)\b|\bweekly (?:summary|intake|average|progress)\b|\bin a week\b",
    _I,
)
_PERIOD_YESTERDAY = re.compile(r"\byesterday\b|\blast night\b", _I)
_MAX_KCAL = re.compile(
    r"\b(?:under|below|less than|max(?:imum)?(?: of)?|at most|up to|within|no more than|limit(?:ed)? to|capped at|around|about)\s+"
    r"(?P<a>\d{3,4})\s*(?:k?cals?|calories|kcal)\b|"
    r"\b(?P<b>\d{3,4})\s*(?:k?cals?|calories|kcal)\s+(?:a day|per day|daily|max|limit|(?:meal |diet )?plan)\b",
    _I,
)
_WATER_ONLY = re.compile(r"^(?:plain |drinking |mineral |cold |warm |hot |fresh |some )?water$", _I)
_TARGETS = re.compile(
    r"\b(my|daily)\s+(calorie|macro|protein|nutrition)?\s*(targets?|goals?|needs?)\b|"
    r"how many (calories|kcal) (should|do) i (eat|need)\b(?!.*\b(left|remaining|today|so far)\b)|what('?s| is) my (bmr|tdee|target|calorie)|\b(bmr|tdee)\b",
    _I,
)
_UNDO = re.compile(
    r"\bundo\b|\b(remove|delete|cancel|take (off|out))\b.{0,30}\b(last|previous|latest|recent|that)\b|"
    r"\bi didn'?t (eat|have) (that|it)\b",
    _I,
)
_FOOD_INFO = [
    re.compile(
        r"(?:how (?:many|much)\s+)?(?:calories|kcal|protein|carbs?|carbohydrates?|fat|macros|nutrition|nutrients|sugars?|"
        r"fib(?:re|er)|sodium|salt|cholesterol|vitamins?|iron|calcium)"
        r"\s+(?:are\s+|is\s+)?(?:in|of|does|do|has|have|for)\s+(?:a |an |the |one |1 )?(?P<q>[a-z][a-z \-']+?)\s*(?:have|contain|has)?\s*[?.!]*$",
        _I,
    ),
    re.compile(
        r"\bis\s+(?:a |an |the )?(?P<q>[a-z][a-z \-']+?)\s+(?:healthy|vegan|vegetarian|veg|gluten[- ]free|dairy[- ]free|"
        r"safe|good for|ok|okay|fattening|high in|low in|good)\b",
        _I,
    ),
    re.compile(
        r"\bcan\s+i\s+(?:eat|have|take)\s+(?:a |an |the |some )?(?P<q>[a-z][a-z \-']+?)\s+(?:if|when|while|to|for|during|on|at|before|after)\b",
        _I,
    ),
    re.compile(
        r"\b(?:tell me about|nutrition (?:facts )?(?:for|of)|what'?s in)\s+(?:a |an |the )?(?P<q>[a-z][a-z \-']+?)\s*[?.!]*$",
        _I,
    ),
]
_SUGGEST = re.compile(
    r"\b(suggest|recommend|ideas?)\b(?!.*\b(meal plan|diet plan|menu|plan)\b)|"
    r"what (can|could) i (eat|have|snack on|grab)\b|"
    r"what should i (eat|have|snack on|grab)\b.*\b(left|remaining|snack|protein|light|healthy|low|high|quick|now|with)\b|"
    r"\b(snack|food|meal)s? (ideas?|options?|suggestions?)\b|something (light|healthy|high|low|quick|sweet|filling)\b|"
    r"\b(high|more)[- ]protein\b.*\b(snack|food|option|meal|breakfast|lunch|dinner)\b|"
    r"\b(?:before|after|pre|post)[- ]?(?:a |my |the )?(?:workout|work-out|gym|run|exercise|training|session|walk)\b|"
    r"\b(?:healthiest|healthy|best|good|light|quick)\s+(?:breakfast|lunch|dinner|snack)s?\b(?!\s*plan)|"
    r"\b(?:swap|replace|change|switch)\b.{0,25}\b(?:breakfast|lunch|dinner|snack)\b",
    _I,
)
_HIGH_PROTEIN = re.compile(
    r"high[- ]protein|protein[- ]rich|more protein|protein snack|rich in protein|\b(?:after|post)[- ]?(?:a |my |the )?"
    r"(?:workout|work-out|gym|run|exercise|training|session)\b",
    _I,
)
_LOW_CARB = re.compile(r"less carbs?|low[- ]carb|fewer carbs?|lower in carbs?|no carbs?", _I)
_GREETING = re.compile(
    r"^\s*(hi|hii+|hello|hey|yo|thanks|thank you|thx|ok|okay|cool|good (morning|evening|night|afternoon)|namaste|bye)\b"
    r"(\s+[a-z']+){0,3}[\s!.,]*$",
    _I,
)
_HELP = re.compile(
    r"\b(help|how does this work|commands|what (?:else )?(?:can|could) (?:you|u) do|what do (?:you|u) do|"
    r"how (?:can|could|do) (?:you|u) help|who are you|what are you)\b",
    _I,
)
_PLAN = re.compile(
    r"(meal|diet|food|eating)\s+plan|plan\s+(my|a|for|me)|what should i eat|"
    r"suggest\s+(me\s+)?(a\s+)?(meal|menu)|(create|make|generate|build|give|get|show|need|want|prepare|design|write)\b.{0,40}\bplan\b|\bmenu\b",
    _I,
)
_PROGRESS = re.compile(
    r"progress|how am i doing|summary|so far|calories (left|remaining)|what have i eaten|what (?:did|have) i (?:eat|eaten|have|had)\b|what i (?:ate|had)\b|"
    r"(?:am i|are we) (?:eating|getting|having) (?:enough|too much|too little|too many)\b|\b(?:enough|too much|too little) (?:protein|calories|carbs|fat)\b|"
    r"how (?:much|many) (?:calories|kcal|protein|carbs?|fat)\b.{0,25}\b(?:this week|last week|yesterday)\b|"
    r"today'?s (intake|total)|my (macros|intake)|how many calories (have|did|do)|"
    r"how (much|many) (calories|kcal|protein|carbs?|fat)\b.{0,25}\b(have i|did i|do i have|so far|today|left|remaining)",
    _I,
)
_LOG_VERB = re.compile(
    r"(?:\bi\s+(?:just\s+|also\s+|only\s+)?(?:had|ate|have had|eaten|drank|consumed)|\bate\b|\bhad\b|"
    r"\blog(?:ged)?\b|\badd(?:ed)?\b|\bconsumed\b)\s+(?P<rest>.+)",
    _I,
)
_MEAL_TYPE = re.compile(
    r"\b(?:for|as|at|in the|during)\s+(?:(?:my|a|an|the)\s+)?(breakfast|brunch|lunch|dinner|supper|snacks?)\b", _I
)
_TIME_WORDS = re.compile(r"\b(today|yesterday|just now|earlier|this morning|tonight|last night|a while ago)\b", _I)
_SPLIT = re.compile(r",|\band\b|&|\+|\bplus\b", _I)
_NUM_WORDS = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "half": 0.5,
    "couple of": 2.0,
}
_QTY = re.compile(
    r"^(?P<q>\d+/\d+|\d+(?:\.\d+)?|(?:a couple of|couple of|an|a|one|two|three|four|five|six|half)\b)\s*"
    r"(?P<u>(?:g|gm|gms|grams?|kg|ml|l|lt|liters?|litres?|cups?|bowls?|plates?|pieces?|slices?|glass(?:es)?|"
    r"servings?|tbsp|tsp|handfuls?|scoops?|cobs?)\b)?\s*(?:of\s+)?(?P<name>.+)$",
    _I,
)
_JUNK = {"it", "them", "something", "food", "meal", "stuff", "nothing", "lot", "lots"}

# Romanised Hindi reports are verb-final: "maine do roti aur dal khayi", "lunch mein 2 roti khaya".
_HINGLISH = re.compile(
    r"^(?P<rest>.+?)\s+(?:khaya|khayi|khaye|khaaya|khaayi|piya|liya|li)(?:\s+(?:tha|thi|the|hai))?[\s.!]*$", _I
)
_HINGLISH_NUMBERS = {"ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4", "paanch": "5", "aadha": "half"}
# A statement that something was NOT eaten, or a question about it, must never become a log entry.
_HINGLISH_NOT_A_REPORT = re.compile(r"\b(nahi|nahin|nahee|nhi|mat|kya|kuch|kab|kitna|kitni)\b", _I)
_NEGATED = re.compile(
    r"\b(not|never|no longer|(?:did|have|had|do|was|were)n['’]?t|(?:should|could|would) (?:i|have))\b", _I
)
_CLAUSE_BREAK = re.compile(r"[,.;!?]|\bbut\b", _I)
_HINGLISH_MEAL = re.compile(r"\b(breakfast|nashta|nashte|lunch|dinner|snacks?)\s+(?:mein|me|main)\b", _I)


def _from_hinglish(text: str) -> str | None:
    """Rewrite a Hinglish meal report as the English form the parser already understands."""
    m = _HINGLISH.match(text.strip())
    if not m or _HINGLISH_NOT_A_REPORT.search(text):
        return None
    rest = m.group("rest")
    meal = _HINGLISH_MEAL.search(rest)
    rest = _HINGLISH_MEAL.sub(" ", rest)
    rest = re.sub(r"\b(?:maine|mene|aaj|abhi|subah|raat|ko)\b", " ", rest, flags=_I)
    yesterday = bool(re.search(r"\bkal\b", rest, _I))  # with a past-tense verb, "kal" means yesterday
    rest = re.sub(r"\bkal\b", " ", rest, flags=_I)
    rest = re.sub(r"\baur\b", "and", rest, flags=_I)
    words = [_HINGLISH_NUMBERS.get(w.lower(), w) for w in rest.split()]
    if not words:
        return None
    when = " yesterday" if yesterday else ""
    name = meal.group(1).lower() if meal else ""
    suffix = f" for {'breakfast' if name.startswith('nasht') else name}" if name else ""
    return f"I had {' '.join(words)}{suffix}{when}"


# "chawal and daal for dinner": a list of food and a meal, no verb. It may report a meal or ask about one.
_BARE_MEAL = re.compile(
    r"^(?P<rest>[^?]{2,80}?)\s+(?:for|at)\s+(?P<meal>breakfast|lunch|dinner|snacks?)(?:\s+(?P<day>today|yesterday))?"
    r"\s*[.!]*$",
    _I,
)
_NOT_A_BARE_LIST = re.compile(
    r"\b(?:i|you|we|my|me|want|need|make|give|suggest|recommend|plan|recipe|ideas?|options?|something|anything|will|"
    r"would|might|may|maybe|planning|going|tomorrow|cook|order|buy|add|log|remove|delete|cancel|skip|please|or|no|"
    r"without)\b",
    _I,
)


def bare_meal(text: str) -> tuple[list[MealItemExtract], bool] | None:
    """(items, was it yesterday) for a verb-less "X and Y for dinner". The caller must confirm before saving."""
    m = _BARE_MEAL.match(text.strip())
    if not m or _QUESTION_START.search(text) or _NEGATED.search(text) or _HINGLISH_NOT_A_REPORT.search(text):
        return None
    rest = m.group("rest")
    if _NOT_A_BARE_LIST.search(rest):
        return None
    word = m.group("meal").lower()
    meal = MealType.SNACK if word.startswith("snack") else MealType(word)
    parsed = [_parse_chunk(chunk) for chunk in _SPLIT.split(rest)]
    items = [MealItemExtract(name=p[0], quantity=p[1], unit=p[2], meal_type=meal) for p in parsed if p]
    if not items or len(items) != len(parsed):
        return None
    return items, (m.group("day") or "").lower() == "yesterday"


def _num(token: str) -> float:
    token = token.lower()
    if token in _NUM_WORDS:
        return _NUM_WORDS[token]
    if "/" in token:
        a, b = token.split("/")
        return float(a) / float(b) if float(b) else 1.0
    return float(token)


def _first_by_position(options: list[tuple[T, re.Pattern[str]]], text: str) -> T | None:
    best: tuple[int, T] | None = None
    for value, pattern in options:
        m = pattern.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), value)
    return best[1] if best else None


def _extract_profile(text: str) -> ProfileExtract:
    p = ProfileExtract()

    if (
        (m := re.search(r"\b(\d{2})\s*(?:years?|yrs?|y\.?o\.?|yo)\b", text, _I))
        or (m := re.search(r"\bage[d]?\s*(?:is|of|:)?\s*(\d{2})\b", text, _I))
        or (m := re.search(r"\bi\s*(?:am|'m|’m)\s*(\d{2})\b(?!\s*(?:kg|cm|lb|k))", text, _I))
    ):
        p.age = int(m.group(1))

    if re.search(r"\b(female|woman|girl|lady)\b", text, _I):
        p.sex = Sex.FEMALE
    elif re.search(r"\b(male|man|boy|guy)\b", text, _I):
        p.sex = Sex.MALE

    for m in re.finditer(r"(\d{2,3}(?:\.\d+)?)\s*(kgs?|kilos?|kilograms?|lbs?|pounds?)\b", text, _I):
        value = float(m.group(1)) * (1.0 if m.group(2).lower().startswith("k") else _LB_TO_KG)
        if _GOAL_CTX.search(text[max(0, m.start() - 35) : m.start()]):
            p.goal_weight_kg = round(value, 1)
        elif p.weight_kg is None:
            p.weight_kg = round(value, 1)

    if m := re.search(r"\b(\d{3})\s*cm\b", text, _I):
        p.height_cm = float(m.group(1))
    elif m := re.search(r"\b([12](?:\.\d{1,2}))\s*m\b", text, _I):
        p.height_cm = round(float(m.group(1)) * 100, 1)
    elif m := re.search(r"\b(\d)\s*(?:'|ft|feet|foot)\s*(\d{1,2})?\s*(?:\"|in\b|inches)?", text, _I):
        feet, inches = int(m.group(1)), int(m.group(2) or 0)
        p.height_cm = round((feet * 12 + inches) * 2.54, 1)

    for level, pattern in _ACTIVITY:
        if pattern.search(text):
            p.activity_level = level
            break

    p.goal_type = _first_by_position(_GOALS, text)

    if re.search(r"\bnon[- ]?veg(etarian)?\b|\bomnivore\b|\beat (everything|meat)\b", text, _I):
        p.diet = Diet.OMNIVORE
    elif re.search(r"\bvegan\b", text, _I):
        p.diet = Diet.VEGAN
    elif re.search(r"\b(vegetarian|veggie|pure veg|veg)\b", text, _I) or _VEG_SIGNAL.search(text):
        p.diet = Diet.VEGETARIAN

    if _ALLERGY_TRIGGER.search(text):
        p.allergies = [a for a, pat in _ALLERGENS.items() if pat.search(text)]
    return p


_NOT_A_FOOD = re.compile(r"\b(i|me|my|it|that|this|today|had|have|eaten|left|remaining|far|total|day)\b", re.I)
_BUDGET = re.compile(r"\b(\d{2,4})\s*(?:k?cals?|calories|kcal)\b", re.I)


def _food_query(text: str) -> str | None:
    for pattern in _FOOD_INFO:
        if m := pattern.search(text.strip()):
            q = m.group("q").strip(" ?.!'-")
            if q and q.lower() not in _JUNK and not _NOT_A_FOOD.search(q):
                return q
    return None


def _topic(text: str) -> Topic | None:
    for topic, pattern in _TOPICS:
        if pattern.search(text):
            return topic
    return None


def _clean_food(name: str) -> str:
    name = _COMPARE_TAIL.sub("", name.strip(" ?.!'-,"))
    return re.sub(r"^(?:the|a|an|some|of)\s+", "", name, flags=_I).strip()


def _compare_query(text: str) -> tuple[str, str] | None:
    for pattern in _COMPARE:
        if m := pattern.search(text.strip()):
            a, b = _clean_food(m.group("a")), _clean_food(m.group("b"))
            if a and b and a.lower() != b.lower() and not (_NOT_A_FOOD.search(a) or _NOT_A_FOOD.search(b)):
                return a, b
    return None


def _forget_scope(text: str) -> str | None:
    if m := _FORGET_ITEM.search(text.strip()):
        return m.group("x").strip()
    if re.search(r"dislike|preference|don'?t like", text, _I):
        return "dislikes"
    if re.search(r"condition|diabet|pregnan|kidney|cancer|heart", text, _I):
        return "conditions"
    if re.search(r"everything|\ball\b", text, _I):
        return "all"
    return None


_DISLIKE_JUNK = {"it", "that", "this", "them", "anything", "any", "food", "much", "really", "spicy food", "so"}


def _dislikes(text: str) -> list[str]:
    found: list[str] = []
    for m in _DISLIKE.finditer(text):
        raw = m.group("x") or m.group("y") or m.group("z") or ""
        for part in re.split(r",|\band\b|\bor\b", raw, flags=_I):
            word = part.strip(" .!?'-").lower()
            if word and word not in _DISLIKE_JUNK and len(word.split()) <= 3 and word not in found:
                found.append(word)
    return found


def _parse_chunk(chunk: str) -> tuple[str, float | None, str | None] | None:
    chunk = chunk.strip(" .!?;:-")
    chunk = re.sub(r"^(some|my|the)\s+", "", chunk, flags=_I)
    quantity: float | None = None
    unit: str | None = None
    for _ in range(2):  # handles "half a bowl of rice"
        m = _QTY.match(chunk)
        if not m:
            break
        q = _num(m.group("q"))
        quantity = q if quantity is None else quantity * q
        unit = m.group("u") or unit or None
        chunk = m.group("name").strip()
        if not re.match(r"^(a|an)\s+", chunk, _I):
            break
        chunk = "1 " + re.sub(r"^(a|an)\s+", "", chunk, flags=_I)  # "half a bowl of" -> 0.5 x "1 bowl of"
    name = chunk.strip(" .!?;:-")
    if len(name) < 2 or name.lower() in _JUNK:
        return None
    return name, quantity, unit.lower() if unit else None


def _extract_meal(text: str) -> list[MealItemExtract]:
    m = _LOG_VERB.search(text)
    while m and _NEGATED.search(_CLAUSE_BREAK.split(text[: m.start()])[-1] + text[m.start() : m.start("rest")]):
        m = _LOG_VERB.search(text, m.start("rest"))  # "I didn't have lunch but I had a banana": skip to the next verb
    if not m:
        return []
    rest = m.group("rest")
    meal_type: MealType | None = None
    if mt := _MEAL_TYPE.search(rest):
        word = mt.group(1).lower()
        meal_type = {
            "breakfast": MealType.BREAKFAST,
            "brunch": MealType.BREAKFAST,
            "lunch": MealType.LUNCH,
            "dinner": MealType.DINNER,
            "supper": MealType.DINNER,
        }.get(word, MealType.SNACK)
        rest = _MEAL_TYPE.sub("", rest)
    rest = _TIME_WORDS.sub("", rest)
    items = []
    for chunk in _SPLIT.split(rest):
        chunk = re.split(r"\bbut\b", chunk, flags=_I)[0]  # "2 rotis but no dal": nothing after "but" was eaten
        if re.match(r"\s*(no|not|nothing)\b", chunk, _I):
            continue
        parsed = _parse_chunk(chunk)
        if parsed:
            name, qty, unit = parsed
            items.append(MealItemExtract(name=name, quantity=qty, unit=unit, meal_type=meal_type))
    return items


class RuleBasedLLM:
    name = "rule_based"

    async def analyze_turn(self, message: str, history: Sequence[str]) -> TurnAnalysis:  # noqa: ARG002
        text = message.strip()
        is_question = bool(_QUESTION_START.search(text)) or text.endswith("?")
        if not is_question and (english := _from_hinglish(text)):
            text = english
        # Only the statement clauses describe the user. A question ("can I eat rice if I'm trying to lose weight?",
        # "is dal vegan?") must never write the profile.
        statements = _statement_text(text)
        profile = _extract_profile(statements) if statements else ProfileExtract()
        items = [] if is_question and not _LOG_VERB.search(text) else _extract_meal(text)
        has_profile = bool(profile.to_updates())
        query: str | None = None
        query2: str | None = None
        topic: Topic | None = None
        forget: str | None = None
        dislikes: list[str] = []

        if items and all(_WATER_ONLY.match(i.name.strip()) for i in items):  # water has no calories: nothing to log
            items, topic = [], Topic.HYDRATION
        topic = topic or _topic(text)

        if _HELP.search(text) and not has_profile:
            intent = Intent.HELP
        elif _FORGET.search(text):
            intent, forget = Intent.FORGET, _forget_scope(text)
        elif _MEMORY.search(text):
            intent = Intent.MEMORY
        elif _UNDO.search(text):
            intent = Intent.UNDO
        elif topic is not None and not items:
            intent = Intent.KNOWLEDGE
        elif _TARGETS.search(text) and not has_profile:
            intent = Intent.TARGETS
        elif (pair := _compare_query(text)) is not None:
            intent, (query, query2) = Intent.COMPARE, pair
        elif not items and (query := _food_query(text)) is not None:
            intent = Intent.FOOD_INFO
        elif (_SUGGEST.search(text) or _SKIPPED.search(text)) and not items:
            intent = Intent.SUGGEST
        elif _PLAN.search(text):
            intent = Intent.MEAL_PLAN
        elif items and not (has_profile and not _MEAL_TYPE.search(text)):
            intent = Intent.LOG_MEAL
        elif _PROGRESS.search(text):
            intent = Intent.PROGRESS
        elif has_profile:
            intent = Intent.PROFILE_UPDATE
        elif ((dislikes := _dislikes(statements)) or detect_conditions(statements)) and not is_question:
            intent = Intent.PROFILE_UPDATE  # memory-only: "I don't like paneer", "I have kidney disease"
        elif _GREETING.search(text):
            intent = Intent.SMALLTALK
        else:
            intent = Intent.OUT_OF_SCOPE
        if intent != Intent.FORGET and not dislikes and not is_question:
            dislikes = _dislikes(statements)

        meal_type = None
        if intent == Intent.SUGGEST:
            if sk := _SKIPPED.search(text):
                meal_type = MealType(sk.group("m").lower())
            elif _PRE_POST_WORKOUT.search(text) or re.search(r"\bsnack", text, _I):
                meal_type = MealType.SNACK
            elif mt := _ANY_MEAL.search(text):
                word = mt.group(1).lower()
                meal_type = (
                    MealType.SNACK
                    if word.startswith("snack")
                    else MealType({"brunch": "breakfast", "supper": "dinner"}.get(word, word))
                )
        period = Period.TODAY
        if intent in (Intent.PROGRESS, Intent.LOG_MEAL):
            if _PERIOD_WEEK.search(text) and intent == Intent.PROGRESS:
                period = Period.WEEK
            elif _PERIOD_YESTERDAY.search(text):
                period = Period.YESTERDAY
        cap = _MAX_KCAL.search(text) if intent == Intent.MEAL_PLAN else None
        return TurnAnalysis(
            intent=intent,
            profile=profile,
            meal_items=items if intent == Intent.LOG_MEAL else [],
            query=query if intent in (Intent.FOOD_INFO, Intent.COMPARE) else None,
            query2=query2,
            topic=topic if intent == Intent.KNOWLEDGE else None,
            period=period,
            max_kcal=float(cap.group("a") or cap.group("b")) if cap else None,
            dislikes=dislikes,
            forget=forget,
            budget_kcal=float(b.group(1)) if intent == Intent.SUGGEST and (b := _BUDGET.search(text)) else None,
            high_protein=intent == Intent.SUGGEST and bool(_HIGH_PROTEIN.search(text)),
            low_carb=intent == Intent.SUGGEST and bool(_LOW_CARB.search(text)),
            meal_type=meal_type,
        )

    async def propose_meals(
        self,
        candidates: Mapping[MealType, Sequence[FoodItem]],  # noqa: ARG002
        targets: Targets,  # noqa: ARG002
        diet: Diet,  # noqa: ARG002
        allergies: Sequence[Allergen],  # noqa: ARG002
    ) -> PlanProposal:
        # No opinion: the planner's deterministic algorithm builds the plan.
        return PlanProposal(meals=[MealProposal(meal_type=mt, food_ids=[]) for mt in candidates])
