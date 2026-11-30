"""Text normalisation shared by every retriever."""

from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "with",
        "and",
        "some",
        "my",
        "bowl",
        "bowls",
        "cup",
        "cups",
        "plate",
        "plates",
        "piece",
        "pieces",
        "slice",
        "slices",
        "glass",
        "glasses",
        "serving",
        "servings",
        "small",
        "large",
        "medium",
        "fresh",
        "homemade",
        "little",
        "handful",
    ]
)
_PROTECTED_SUFFIXES = ("ss", "us")


def normalize(text: str) -> str:
    text = text.lower().replace("&", " and ")
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def stem(token: str) -> str:
    """Tiny plural stemmer: enough for food names, deterministic and dependency-free."""
    if len(token) <= 3 or token.endswith(_PROTECTED_SUFFIXES):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("oes"):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in normalize(text).split() if t not in _STOP]


def canonical(text: str) -> str:
    """Normalised, stop-word-free, stemmed string; the form fuzzy matching compares."""
    return " ".join(tokenize(text))
