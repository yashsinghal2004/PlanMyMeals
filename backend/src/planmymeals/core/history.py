"""Keeps a long conversation inside the model's context window.

The whole chat is stored; only what fits is sent to the model: the newest turns, trimmed from the oldest end,
always starting on a user turn, with a note so the model knows earlier turns exist.
"""

from __future__ import annotations

DEFAULT_MAX_CHARS = 12_000
OMITTED_NOTE = "[Earlier messages in this conversation are not shown here.]\n\n"


def fit_history(turns: list[tuple[str, str]], max_chars: int = DEFAULT_MAX_CHARS) -> list[tuple[str, str]]:
    if sum(len(c) for _, c in turns) <= max_chars:
        return turns
    kept: list[tuple[str, str]] = []
    used = 0
    for role, content in reversed(turns):
        if kept and used + len(content) > max_chars:
            break
        kept.append((role, content))
        used += len(content)
    kept.reverse()
    while len(kept) > 1 and kept[0][0] != "user":  # never open on an assistant turn
        kept.pop(0)
    if len(kept) < len(turns):
        role, content = kept[0]
        kept[0] = (role, OMITTED_NOTE + content)
    return kept
