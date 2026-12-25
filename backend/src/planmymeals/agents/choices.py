"""Reading a short answer to "which one did you mean?"."""

from __future__ import annotations

import re
from typing import Any

_ORDINALS = {"first": 1, "1st": 1, "one": 1, "second": 2, "2nd": 2, "two": 2, "third": 3, "3rd": 3, "three": 3}
_SKIP = {"skip", "none", "neither", "cancel", "no", "nope", "none of these", "nevermind", "never mind"}
_FILLER = {"the", "one", "please", "i", "meant", "mean", "it", "was", "is", "option", "a", "an", "of", "number"}


def parse_choice(message: str, options: list[Any]) -> int | None:
    """Return the 0-based chosen option, -1 for "skip", or None if the message isn't an answer."""
    text = message.strip().lower().rstrip(".!")
    if text in _SKIP:
        return -1
    if m := re.fullmatch(r"(?:option\s*|number\s*|#)?(\d)[.)]?", text):
        n = int(m.group(1))
        return n - 1 if 1 <= n <= len(options) else None
    all_words = re.findall(r"[a-z0-9]+", text)
    words = {w for w in all_words if w not in _FILLER} or set(all_words)
    if len(words) == 1 and (word := next(iter(words))) in _ORDINALS:
        n = _ORDINALS[word]
        return n - 1 if n <= len(options) else None
    if words:
        matches = [i for i, f in enumerate(options) if words <= set(re.findall(r"[a-z]+", f.name.lower()))]
        if len(matches) == 1:
            return matches[0]
    return None
