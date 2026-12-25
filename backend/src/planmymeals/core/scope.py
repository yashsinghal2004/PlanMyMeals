"""Per-request scope for the agent's tools.

Set once per chat turn. The tools read it, so the *model never supplies or sees a user id*: it cannot ask for
another user's data, whatever a prompt-injected message says.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from planmymeals.data.catalog import FoodCatalog
    from planmymeals.retrieval.hybrid import HybridRetriever
    from planmymeals.services.memory import MemoryService
    from planmymeals.services.planning import PlanningService
    from planmymeals.services.profile import ProfileService
    from planmymeals.services.tracking import TrackingService


@dataclass(frozen=True)
class AgentDeps:
    """The services the tools may call (built once in the composition root)."""

    catalog: FoodCatalog
    retriever: HybridRetriever
    profiles: ProfileService
    tracking: TrackingService
    planning: PlanningService
    memory: MemoryService


ACTIVE_USER: ContextVar[str | None] = ContextVar("active_user", default=None)
ACTIVE_DEPS: ContextVar[AgentDeps | None] = ContextVar("active_deps", default=None)


@dataclass
class ActionScope:
    """The user action being served. Writes derive their idempotency keys from it and report back into it."""

    user_id: str
    action_id: str
    conversation_id: str = ""
    writes: list[dict] = field(default_factory=list)  # receipts committed by this action
    profile_changed: bool = False  # a non-food write (profile, memory) succeeded
    duplicates_prevented: int = 0


ACTIVE_ACTION: ContextVar[ActionScope | None] = ContextVar("active_action", default=None)


def current() -> tuple[str, AgentDeps]:
    """The signed-in user and services of this turn; refuses to run outside a request."""
    user, deps = ACTIVE_USER.get(), ACTIVE_DEPS.get()
    if user is None or deps is None:
        raise RuntimeError("tool called outside a chat turn")
    return user, deps
