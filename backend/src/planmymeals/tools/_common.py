"""Helpers shared by the tools. Tools return JSON text: `display` is code-produced text the model must relay as is."""

from __future__ import annotations

import json
from typing import Any

from planmymeals.retrieval.hybrid import Resolution


def reply(display: str, *, show: bool = True, **data: Any) -> str:
    """`display` is code-built text shown to the user as a card; show=False keeps it for the model only."""
    return json.dumps({"ok": True, "display": display, "show": show, **data}, default=str)


def refuse(reason: str, **data: Any) -> str:
    """A refusal is a normal, structured result: the model relays it instead of retrying or working around it."""
    return json.dumps({"ok": False, "refused": True, "display": reason, **data}, default=str)


def not_found(found: Resolution) -> bool:
    weak = found.status == "ambiguous" and len(found.hits) == 1 and found.hits[0].coverage < 0.99
    return found.status == "not_found" or found.best is None or weak  # a lone partial-word match is no answer
