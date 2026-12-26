"""MCP server (official SDK, `MCPServer`): thin, typed adapters over the existing services.

Principles (the same ones the REST API follows):
  * Identity is a verified JWT. No tool takes a `user_id`; the model cannot address another user's data.
  * Guardrails live in the services (plan gate, verifier, allergy filter, calorie floors), so any client gets them.
  * The model supplies language; code owns every number. Tools return computed values, never ask the model for any.
  * Safety refusals are *results* (`status="blocked"`), not crashes, so agents relay them instead of retrying.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Annotated

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from planmymeals import __version__
from planmymeals.api.schemas import FoodOut
from planmymeals.container import Container
from planmymeals.core.telemetry import Telemetry
from planmymeals.domain.models import (
    ActivityLevel,
    Allergen,
    Diet,
    FoodItem,
    GoalType,
    MealItemIn,
    MealType,
    ResolvedItem,
    Sex,
    Targets,
)
from planmymeals.domain.nutrition import compute_targets
from planmymeals.domain.safety import DISCLAIMER, screen_message
from planmymeals.mcp_server.identity import (
    AuthenticationError,
    JwtTokenVerifier,
    RateLimiter,
    build_rate_limiter,
    verify_bearer,
)
from planmymeals.mcp_server.models import (
    Clarification,
    CoachReply,
    Deleted,
    FoodHit,
    FoodMention,
    FoodSearchResult,
    History,
    HistoryDay,
    LatestPlan,
    LoggedItem,
    LogResult,
    PlanResult,
    ProfileResult,
)
from planmymeals.services.actions import ACTION_ID_PATTERN, ActionBusyError
from planmymeals.services.planning import MAX_PLAN_DAYS
from planmymeals.services.tracking import DaySummary, IdempotencyConflictError, WriteFailedError

log = logging.getLogger("planmymeals.mcp")

DELETE_PHRASE = "DELETE MY DATA"
MAX_BACKFILL_DAYS = 365

RequestId = Annotated[
    str | None,
    Field(pattern=ACTION_ID_PATTERN, description="Your id for this user request; reuse it only to retry it"),
]

INSTRUCTIONS = f"""\
PlanMyMeals: computed nutrition targets, meal plans and food logging for ONE signed-in user.

Routing policy:
- Never estimate calories/macros yourself. Use get_nutrition_targets, search_foods, log_meal and generate_meal_plan; \
all numbers come from the server.
- Missing profile fields -> ask the user, then update_profile. Do not guess or invent values.
- Logging food: log_meal with what the user said. If `needs_clarification` is returned, ask which option they meant, \
then call log_food with the chosen food_id. Report `not_found` items honestly.
- Questions about progress: get_daily_summary / get_history. Planning: generate_meal_plan.
- If a result has status "blocked" or a safety message, relay it kindly and stop. Do not retry with altered inputs \
or try to work around it. {DISCLAIMER}
- No tool needs a user id; never ask the user for one.
"""

_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_WRITE = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}
_WRITE_IDEMPOTENT = {**_WRITE, "idempotentHint": True}
_DESTRUCTIVE = {**_WRITE_IDEMPOTENT, "destructiveHint": True}


def food_out(food: FoodItem) -> FoodOut:
    return FoodOut.of(food)


class PlanMyMealsMCP:
    """Cross-cutting concerns shared by every tool: identity, rate limiting, auditing, input hygiene."""

    REVERIFY_SECONDS = 60

    def __init__(
        self,
        container: Container,
        *,
        static_user_id: str | None = None,
        static_token: str | None = None,
        telemetry: Telemetry | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.c = container
        self.static_user_id = static_user_id
        self.static_token = static_token  # stdio: re-verified periodically so revocation/expiry take effect
        self._verified_at = time.monotonic()
        self.limiter = rate_limiter or build_rate_limiter(container)
        self.telemetry = telemetry or Telemetry()

    def user_id(self) -> str:
        if self.static_user_id:  # stdio: identity fixed at startup from PMM_MCP_TOKEN
            return self.static_user_id
        token = get_access_token()  # HTTP: set by the SDK's bearer-auth middleware for this request
        if token is None:
            raise ToolError("Not authenticated.")
        if not token.subject:
            raise ToolError("Not authenticated.")
        return token.subject

    async def reverify(self) -> None:
        """A long-running stdio process must notice a revoked/expired token or a deleted account."""
        if not (self.static_token and self.static_user_id):
            return
        if time.monotonic() - self._verified_at < self.REVERIFY_SECONDS:
            return
        try:
            current = await verify_bearer(self.c, self.static_token)
        except AuthenticationError as exc:
            raise ToolError(f"Session no longer valid ({exc}). Issue a new token and restart the server.") from None
        if current != self.static_user_id:
            raise ToolError("Session no longer valid. Restart the server.")
        self._verified_at = time.monotonic()

    @asynccontextmanager
    async def call(self, tool: str) -> AsyncIterator[str]:
        """Auth + rate limit + audit log + error hygiene around every tool body."""
        uid = self.user_id()
        await self.reverify()
        who = hashlib.sha256(uid.encode()).hexdigest()[:12]  # pseudonymous in logs
        if not await self.limiter.allow(uid):
            log.warning("tool rate-limited", extra={"tool": tool, "user": who})
            self.telemetry.record_tool(tool, "rate_limited", 0)
            raise ToolError("Rate limit exceeded. Wait a minute before calling more tools.")
        start, outcome = time.perf_counter(), "ok"
        with self.telemetry.tool_span(tool, who) as span:
            try:
                yield uid
            except ToolError as exc:
                outcome = "refused"
                if "Safety response" in str(exc):
                    outcome = "safety_refusal"
                    self.telemetry.safety_refusals.add(1, {"tool": tool})
                raise
            except Exception as exc:
                outcome = "error"
                log.exception("tool failed", extra={"tool": tool, "user": who})
                self.telemetry.mark(span, outcome, exc)
                raise ToolError("Internal error. Nothing was changed; please try again.") from None
            finally:
                ms = (time.perf_counter() - start) * 1000
                self.telemetry.mark(span, outcome)
                self.telemetry.record_tool(tool, outcome, ms)
                log.info("tool call", extra={"tool": tool, "user": who, "outcome": outcome, "ms": round(ms)})

    @staticmethod
    def screen(text: str) -> None:
        """Crisis / disordered-eating screen for free text, the same one the chat graph runs first."""
        alert = screen_message(text)
        if alert:
            raise ToolError(f"{alert.reply} (Safety response: do not retry this request.)")

    def check_day(self, day: date | None) -> date:
        today = self.c.tracking.clock().date()
        day = day or today
        oldest = today - timedelta(days=MAX_BACKFILL_DAYS)
        if not oldest <= day <= today:
            raise ToolError(f"day must be between {oldest} and {today}.")
        return day

    async def once(
        self, uid: str, request_id: str | None, payload: object, write: Callable[[list[dict] | None], Awaitable[dict]]
    ) -> dict:
        action = f"mcp:{request_id}" if request_id else None
        try:
            return await self.c.actions.once(uid, action, payload, write)
        except IdempotencyConflictError as exc:
            raise ToolError(str(exc)) from None
        except ActionBusyError:
            raise ToolError("That request is still being processed. Retry it with the same request_id.") from None
        except WriteFailedError:
            raise ToolError("Nothing was saved. It is safe to retry.") from None

    async def summary(self, uid: str, day: date) -> DaySummary:
        return await self.c.tracking.day_summary(uid, day, await self.c.profiles.targets(uid))


def build_server(
    container: Container,
    *,
    static_user_id: str | None = None,
    static_token: str | None = None,
    http_auth: bool = False,
    telemetry: Telemetry | None = None,
    rate_limiter: RateLimiter | None = None,
) -> MCPServer:
    """`static_user_id` -> stdio mode; `http_auth=True` -> bearer JWT verified on every request."""
    app = PlanMyMealsMCP(
        container,
        static_user_id=static_user_id,
        static_token=static_token,
        telemetry=telemetry,
        rate_limiter=rate_limiter,
    )
    s = container.settings
    kwargs: dict = {}
    if http_auth:
        kwargs = {
            "token_verifier": JwtTokenVerifier(container),
            "auth": AuthSettings(
                issuer_url=s.mcp_issuer_url,
                resource_server_url=s.mcp_resource_url,
                required_scopes=["meals"],
                # Our self-issued HS256 JWTs carry no `aud`; with an external IdP, set True and verify audience.
                validate_token_resource=False,
            ),
        }
    mcp = MCPServer("PlanMyMeals", instructions=INSTRUCTIONS, version=__version__, **kwargs)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request):  # type: ignore[no-untyped-def]
        from starlette.responses import JSONResponse

        return JSONResponse({"status": "ok", "version": __version__})  # unauthenticated: liveness only, no data

    # ================================================================== profile & targets
    @mcp.tool(annotations=ToolAnnotations(title="Get my profile", **_READ_ONLY))
    async def get_profile() -> ProfileResult:
        """Return the signed-in user's profile and which required fields are still missing."""
        async with app.call("get_profile") as uid:
            p = await container.profiles.get(uid)
            return ProfileResult(profile=p, missing_fields=p.missing_fields)

    @mcp.tool(annotations=ToolAnnotations(title="Update my profile", **_WRITE_IDEMPOTENT))
    async def update_profile(
        age: Annotated[int | None, Field(description="Years, 10-100")] = None,
        sex: Sex | None = None,
        weight_kg: Annotated[float | None, Field(description="30-300")] = None,
        height_cm: Annotated[float | None, Field(description="120-230")] = None,
        activity_level: ActivityLevel | None = None,
        goal_type: GoalType | None = None,
        goal_weight_kg: Annotated[float | None, Field(description="30-300")] = None,
        diet: Diet | None = None,
        allergies: Annotated[list[Allergen] | None, Field(description="Added to any existing allergies")] = None,
    ) -> ProfileResult:
        """Set only the fields the user actually told you. Invalid values are rejected and reported, never stored."""
        async with app.call("update_profile") as uid:
            fields: dict[str, object] = {
                "age": age,
                "sex": sex,
                "weight_kg": weight_kg,
                "height_cm": height_cm,
                "activity_level": activity_level,
                "goal_type": goal_type,
                "goal_weight_kg": goal_weight_kg,
                "diet": diet,
                "allergies": allergies,
            }
            updates = {k: v for k, v in fields.items() if v is not None}
            profile, rejected = await container.profiles.update(uid, updates)
            return ProfileResult(profile=profile, missing_fields=profile.missing_fields, rejected=rejected)

    @mcp.tool(annotations=ToolAnnotations(title="Get calorie & macro targets", **_READ_ONLY))
    async def get_nutrition_targets() -> Targets:
        """BMR, TDEE and daily calorie/macro targets, computed by code (Mifflin-St Jeor) with safety floors applied."""
        async with app.call("get_nutrition_targets") as uid:
            profile = await container.profiles.get(uid)
            if not profile.is_complete:
                raise ToolError(f"Profile incomplete. Ask the user for: {', '.join(profile.missing_fields)}.")
            return compute_targets(profile)

    # ================================================================== foods
    @mcp.tool(annotations=ToolAnnotations(title="Search foods", **_READ_ONLY))
    async def search_foods(
        query: Annotated[str, Field(min_length=1, max_length=100, description='e.g. "paneer", "dal", "oats"')],
        limit: Annotated[int, Field(ge=1, le=25)] = 8,
        only_safe: Annotated[bool, Field(description="Hide foods that conflict with the user's diet/allergies")] = True,
    ) -> FoodSearchResult:
        """Hybrid (BM25 + fuzzy) search over the food catalogue.
        Values are per serving; check `verification` and `allergen_status`."""
        async with app.call("search_foods") as uid:
            app.screen(query)
            profile = await container.profiles.get(uid)
            allergies = set(profile.allergies)
            hits = await container.retriever.search(query, k=limit * 2 if only_safe else limit)
            out: list[FoodHit] = []
            hidden = 0
            for h in hits:
                safe = h.food.is_allowed(profile.diet, allergies)
                if only_safe and not safe:
                    hidden += 1
                    continue
                warnings: list[str] = []
                if not safe:
                    clash = sorted(a.value for a in h.food.allergens & allergies)
                    if clash:
                        warnings = [f"Contains {', '.join(clash)}"]
                    elif allergies and not h.food.allergens_known:
                        warnings = ["Allergens unknown: not confirmed safe"]
                    else:
                        warnings = [f"Not {profile.diet.value}"]
                out.append(
                    FoodHit(
                        **food_out(h.food).model_dump(exclude={"match"}),
                        match=round(h.fuzzy, 1),
                        safe_for_profile=safe,
                        warnings=warnings,
                    )
                )
            return FoodSearchResult(query=query, results=out[:limit], hidden_unsafe=hidden)

    # ================================================================== tracking
    @mcp.tool(annotations=ToolAnnotations(title="Log meals", **_WRITE))
    async def log_meal(
        items: Annotated[list[FoodMention], Field(min_length=1, max_length=20)],
        day: Annotated[date | None, Field(description="Defaults to today; up to 365 days back")] = None,
        request_id: RequestId = None,
    ) -> LogResult:
        """Log what the user ate. Unambiguous foods are logged; ambiguous ones come back in `needs_clarification`
        (ask the user, then call log_food); unknown ones in `not_found`. To retry after a lost response, repeat the
        call with the same `request_id`; without one, never repeat it."""
        async with app.call("log_meal") as uid:
            for it in items:
                app.screen(it.name)
            when = app.check_day(day)

            async def write(saved: list[dict] | None) -> dict:
                if saved is not None:  # an earlier attempt saved, then died: report it, write nothing
                    ids = {i for r in saved for i in r.get("ids", [])}
                    today = await app.summary(uid, when)
                    logged = [
                        LoggedItem(
                            log_id=e.id,
                            food_id=e.food_id,
                            food_name=e.food_name,
                            servings=e.servings,
                            meal_type=MealType(e.meal_type),
                        )
                        for e in today.entries
                        if e.id in ids
                    ]
                    done = LogResult(logged=logged, needs_clarification=[], not_found=[], today=today)
                    return done.model_dump(mode="json")
                res = await container.tracking.resolve([MealItemIn(**i.model_dump()) for i in items])
                ids_ = await container.tracking.log(uid, res.resolved, when) if res.resolved else []
                return LogResult(
                    logged=[
                        LoggedItem(
                            log_id=i,
                            food_id=r.food.id,
                            food_name=r.food.name,
                            servings=r.servings,
                            meal_type=r.meal_type,
                        )
                        for i, r in zip(ids_, res.resolved, strict=True)
                    ],
                    needs_clarification=[
                        Clarification(
                            query=a.query,
                            servings=a.servings,
                            meal_type=a.meal_type,
                            options=[food_out(f) for f in a.options],
                        )
                        for a in res.ambiguous
                    ],
                    not_found=res.not_found,
                    today=await app.summary(uid, when) if res.resolved else None,
                ).model_dump(mode="json")

            payload = [[i.model_dump(mode="json") for i in items], day]
            return LogResult.model_validate(await app.once(uid, request_id, payload, write))

    @mcp.tool(annotations=ToolAnnotations(title="Log one specific food", **_WRITE))
    async def log_food(
        food_id: Annotated[str, Field(description="An id from search_foods or log_meal.needs_clarification")],
        meal_type: MealType,
        servings: Annotated[float, Field(ge=0.1, le=20)] = 1.0,
        day: date | None = None,
        request_id: RequestId = None,
    ) -> DaySummary:
        """Log an exact catalogue food by id (use after the user picks one of the clarification options). Repeat with
        the same `request_id` to retry safely."""
        async with app.call("log_food") as uid:
            food = container.catalog.get(food_id)
            if food is None:
                raise ToolError(f"Unknown food_id {food_id!r}. Use search_foods to find valid ids.")
            when = app.check_day(day)
            item = ResolvedItem(food=food, servings=servings, meal_type=meal_type)

            async def write(saved: list[dict] | None) -> dict:
                if saved is None:
                    await container.tracking.log(uid, [item], when)
                return (await app.summary(uid, when)).model_dump(mode="json")

            payload = [food_id, meal_type, servings, day]
            return DaySummary.model_validate(await app.once(uid, request_id, payload, write))

    @mcp.tool(annotations=ToolAnnotations(title="Daily summary", **_READ_ONLY))
    async def get_daily_summary(
        day: Annotated[date | None, Field(description="Defaults to today")] = None,
    ) -> DaySummary:
        """Entries, totals, per-meal breakdown, targets and what's remaining for a day."""
        async with app.call("get_daily_summary") as uid:
            return await app.summary(uid, app.check_day(day))

    @mcp.tool(annotations=ToolAnnotations(title="Intake history", **_READ_ONLY))
    async def get_history(days: Annotated[int, Field(ge=1, le=90)] = 7) -> History:
        """Daily calorie/macro totals for the last N days."""
        async with app.call("get_history") as uid:
            totals = await container.tracking.history(uid, days)
            return History(days=[HistoryDay(date=d, **m.model_dump()) for d, m in totals.items()])

    @mcp.tool(annotations=ToolAnnotations(title="Delete a log entry", **_DESTRUCTIVE))
    async def delete_log_entry(log_id: Annotated[int, Field(ge=1)]) -> Deleted:
        """Delete one of the user's own log entries (ids come from get_daily_summary). Confirm with the user first."""
        async with app.call("delete_log_entry") as uid:
            return Deleted(deleted=await container.tracking.delete(uid, log_id))

    # ================================================================== planning
    @mcp.tool(annotations=ToolAnnotations(title="Generate a meal plan", **_WRITE))
    async def generate_meal_plan(
        days: Annotated[int, Field(ge=1, le=MAX_PLAN_DAYS, description="Consecutive days to plan (1-7)")] = 1,
    ) -> PlanResult:
        """Build a plan (1-7 days) that fits the user's targets, diet and allergies. Runs the safety gate first
        (adults only, BMI floors) and verifies every day. `plan` is day 1; `plans` has all days. If `status` is
        "blocked", relay the reasons."""
        async with app.call("generate_meal_plan") as uid:
            profile = await container.profiles.get(uid)
            if not profile.is_complete:
                return PlanResult(status="incomplete_profile", missing_fields=profile.missing_fields)
            outcome = await container.planning.generate(uid, profile, days)
            if outcome.plan is None:
                return PlanResult(status="blocked", blocked_reasons=outcome.blocked_reasons, disclaimer=DISCLAIMER)
            return PlanResult(
                status="ok",
                plan=outcome.plan.model_dump(mode="json"),
                plans=[p.model_dump(mode="json") for p in outcome.plans],
                notes=outcome.notes,
                disclaimer=DISCLAIMER,
            )

    @mcp.tool(annotations=ToolAnnotations(title="Latest meal plan", **_READ_ONLY))
    async def get_latest_meal_plan() -> LatestPlan:
        """The most recently generated plan (all days), if any."""
        async with app.call("get_latest_meal_plan") as uid:
            plans = await container.planning.latest_days(uid)
            dumped = [p.model_dump(mode="json") for p in plans]
            return LatestPlan(plan=dumped[0] if dumped else None, plans=dumped)

    # ================================================================== optional / opt-in
    if s.mcp_enable_chat:

        @mcp.tool(annotations=ToolAnnotations(title="Ask the PlanMyMeals coach", **_WRITE))
        async def chat_with_coach(message: Annotated[str, Field(min_length=1, max_length=1000)]) -> CoachReply:
            """Free-text entry into PlanMyMeals' own LangGraph assistant (crisis screening, intent routing, logging
            and planning in one turn). Prefer the specific tools above; use this for open-ended conversation."""
            async with app.call("chat_with_coach") as uid:
                if len(message) > s.max_message_chars:
                    raise ToolError(f"Message too long (max {s.max_message_chars} characters).")
                r = await container.turns.handle(uid, message.strip())
                return CoachReply(reply=r.reply, intent=r.intent, data=r.data)

    if s.mcp_enable_account_deletion:

        @mcp.tool(annotations=ToolAnnotations(title="Delete my account and all data", **_DESTRUCTIVE))
        async def delete_my_data(
            confirm: Annotated[str, Field(description=f'Must be exactly "{DELETE_PHRASE}", typed by the user')],
        ) -> Deleted:
            """Irreversibly erase the account and every row of data (GDPR erasure). Only after explicit user consent."""
            async with app.call("delete_my_data") as uid:
                if confirm != DELETE_PHRASE:
                    raise ToolError(f'Not deleted. The user must confirm with exactly "{DELETE_PHRASE}".')
                await container.auth.delete_account(uid)
                return Deleted(deleted=True)

    # ================================================================== resources (read-only context)
    @mcp.resource("planmymeals://profile", mime_type="application/json", title="My profile")
    async def profile_resource() -> str:
        async with app.call("resource:profile") as uid:
            return (await container.profiles.get(uid)).model_dump_json()

    @mcp.resource("planmymeals://today", mime_type="application/json", title="Today's intake vs targets")
    async def today_resource() -> str:
        async with app.call("resource:today") as uid:
            return (await app.summary(uid, container.tracking.clock().date())).model_dump_json()

    @mcp.resource("planmymeals://plan/latest", mime_type="application/json", title="Latest meal plan")
    async def plan_resource() -> str:
        async with app.call("resource:plan") as uid:
            plan = await container.planning.latest(uid)
            return plan.model_dump_json() if plan else "null"

    @mcp.resource("planmymeals://disclaimer", mime_type="text/plain", title="Medical disclaimer")
    def disclaimer_resource() -> str:
        return DISCLAIMER

    # ================================================================== prompts (reusable workflows)
    @mcp.prompt(title="Plan my day")
    def plan_my_day() -> str:
        return (
            "Help me plan today's meals. 1) get_profile; if fields are missing ask me for them and call "
            "update_profile. 2) get_nutrition_targets. 3) generate_meal_plan and present it clearly with its notes "
            f"and disclaimer. If it is blocked, explain why and stop. {DISCLAIMER}"
        )

    @mcp.prompt(title="Log what I ate")
    def log_what_i_ate(description: str) -> str:
        return (
            f'I ate: "{description}". Call log_meal with each food, quantity and unit. For anything in '
            "needs_clarification ask me which option I meant, then call log_food. Then show how many calories and "
            "grams of protein I have left today (get_daily_summary)."
        )

    @mcp.prompt(title="Weekly review")
    def weekly_review() -> str:
        return (
            "Review my last 7 days: call get_history and get_nutrition_targets, compare average intake with "
            "targets, point out patterns, and suggest two concrete changes. Do not invent numbers."
        )

    return mcp
