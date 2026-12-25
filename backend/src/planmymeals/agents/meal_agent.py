"""Tool-calling meal agent (LangGraph): call_model <-> execute_tools -> verify_output (-> call_model once to repair).

The model chooses tools and writes a short message; code decides everything that matters:
  * before the model: crisis / eating-disorder screening and health-condition memory (core.guardrails.prepare_turn),
    and a code-built summary of the user's state (core.context.build_snapshot)
  * inside the tools: allergen/diet filtering, calorie floors, plan verification (services + domain)
  * after the model: every calorie/macro figure must come from a tool, the state summary, an earlier verified reply or
    the user (core.guardrails.judge_reply). The answer is held back until it passes, so unverified text is never shown.
Tool results reach the user as cards (their own code-built text), not pasted into the model's message.
The model never receives a user id; tools read the signed-in user from `core.scope`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from datetime import date
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from opentelemetry import trace

from planmymeals.agents.offline_graph import ChatOrchestrator, ChatResult
from planmymeals.core import guardrails
from planmymeals.core.context import build_snapshot
from planmymeals.core.history import fit_history
from planmymeals.core.metrics import Metrics
from planmymeals.core.prompts import SYSTEM_PROMPT
from planmymeals.core.scope import ACTIVE_ACTION, ACTIVE_DEPS, ACTIVE_USER, AgentDeps
from planmymeals.tools import ALL_TOOLS, TITLE_BY_TOOL, TOOL_LABELS, TOOLS_BY_NAME

log = logging.getLogger(__name__)

MAX_TOOL_RESULTS = 8  # after this many tool results the model must answer without more tools
HARD_STOP_RESULTS = 12
RECURSION_LIMIT = 30
MAX_REPAIRS = 1


class AgentState(TypedDict, total=False):
    messages: Annotated[Sequence[AnyMessage], add_messages]
    notes: list[str]  # code-decided notes to append to the final reply (medical notes, remembered conditions)
    snapshot: str  # code-built summary of the user's state
    trusted: list[str]  # texts whose figures are already verified: the snapshot and earlier assistant replies
    repairs: int
    repair_pending: bool
    figures_unverified: list[str]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def _is_internal(m: Any) -> bool:
    return bool(getattr(m, "additional_kwargs", {}).get("internal"))


def _tool_result(content: str) -> dict[str, Any] | None:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _display(tool_content: str) -> guardrails.ToolDisplay | None:
    data = _tool_result(tool_content)
    if data is None or not isinstance(data.get("display"), str):
        return None
    return guardrails.ToolDisplay(data["display"], refused=bool(data.get("refused")), show=data.get("show", True))


class MealAgent:
    """Same public surface as ChatOrchestrator (`handle`) plus `stream` for SSE."""

    def __init__(
        self, model: BaseChatModel, deps: AgentDeps, name: str = "agent", metrics: Metrics | None = None
    ) -> None:
        self.model = model
        self.metrics = metrics
        self.deps = deps
        self.name = name
        self._with_tools = model.bind_tools(ALL_TOOLS)
        self._locks: dict[str, asyncio.Lock] = {}
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self) -> Any:
        g = StateGraph(AgentState)
        g.add_node("call_model", self._call_model)
        g.add_node("execute_tools", self._execute_tools)
        g.add_node("verify_output", self._verify_output)
        g.set_entry_point("call_model")
        g.add_conditional_edges(
            "call_model", self._should_continue, {"execute_tools": "execute_tools", "verify_output": "verify_output"}
        )
        g.add_edge("execute_tools", "call_model")
        g.add_conditional_edges(
            "verify_output",
            lambda s: "call_model" if s.get("repair_pending") else END,
            {"call_model": "call_model", END: END},
        )
        return g.compile()

    async def _call_model(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages = list(state["messages"])
        if not any(isinstance(m, SystemMessage) for m in messages):
            prompt = SYSTEM_PROMPT.format(today=date.today().isoformat(), snapshot=state.get("snapshot") or "(unknown)")
            messages = [SystemMessage(content=prompt), *messages]
        results = sum(1 for m in messages if isinstance(m, ToolMessage))
        llm = self._with_tools if results < MAX_TOOL_RESULTS else self.model  # research is capped: force an answer
        started = time.perf_counter()
        with trace.get_tracer("planmymeals").start_as_current_span("pmm.model") as span:
            span.set_attribute("pmm.model", self.name)
            try:
                response = await llm.ainvoke(messages, config)  # config passed so callbacks propagate on py<3.11
            except Exception:
                if self.metrics:
                    self.metrics.llm_calls.labels("agent", "error").inc()
                raise
        if self.metrics:
            self.metrics.llm_calls.labels("agent", "ok").inc()
            self.metrics.llm_latency.labels("agent").observe(time.perf_counter() - started)
            usage = getattr(response, "usage_metadata", None) or {}
            for kind in ("input_tokens", "output_tokens"):
                if usage.get(kind):
                    self.metrics.llm_tokens.labels("agent", kind.split("_")[0]).inc(usage[kind])
        return {"messages": [response]}

    async def _execute_tools(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return {}

        warnings: list[str] = []  # shown with the reply: a tool that raised emits no card of its own

        async def run(call: Any) -> ToolMessage:
            name, call_id = call["name"], call["id"]
            tool = TOOLS_BY_NAME.get(name)
            if tool is None:
                return ToolMessage(
                    content=json.dumps({"ok": False, "display": f"Unknown tool {name}", "show": False}),
                    tool_call_id=call_id,
                    name=name,
                )
            scope = ACTIVE_ACTION.get()
            written = len(scope.writes) if scope else 0
            try:
                out = await tool.ainvoke(call["args"], config)
            except Exception as exc:  # noqa: BLE001 - a tool failure is data for the model, never a crash
                log.warning("tool failed", extra={"tool": name, "error": type(exc).__name__})
                self._count_tool(name, "error")
                if scope and len(scope.writes) > written:  # it saved, then failed: saying "try again" would duplicate
                    text = "Saved, but I couldn't show the summary. Don't send it again; check Today's log."
                    warnings.append(text)
                    out = json.dumps({"ok": True, "display": text, "show": True, "changed": ["log"]})
                else:
                    text = "That didn't work and nothing was saved. Check the details and try again."
                    out = json.dumps({"ok": False, "show": False, "display": text})
            else:
                self._count_tool(name, "ok")
                if scope and (_tool_result(str(out)) or {}).get("changed"):
                    scope.profile_changed = scope.profile_changed or name not in ("log_meal", "undo_last_log")
            # name= is required: the verifier and the UI look tool results up by tool name
            return ToolMessage(content=str(out), tool_call_id=call_id, name=name)

        # Sequential on purpose: tools share one DB session factory and order matters (update_profile before plan)
        results = [await run(c) for c in last.tool_calls]
        return {"messages": results, "notes": [*state.get("notes", []), *warnings]}

    @staticmethod
    def _should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if sum(1 for m in state["messages"] if isinstance(m, ToolMessage)) >= HARD_STOP_RESULTS:
                return "verify_output"
            return "execute_tools"
        return "verify_output"

    async def _verify_output(self, state: AgentState) -> dict[str, Any]:
        msgs = list(state["messages"])
        last = msgs[-1]
        if not isinstance(last, AIMessage):
            return {"repair_pending": False}
        # This turn = everything after the user's latest real message (internal repair notes do not start a turn)
        start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage) and not _is_internal(m)), default=0)
        turn = msgs[start:]
        tool_texts = [m.content for m in turn if isinstance(m, ToolMessage) and isinstance(m.content, str)]
        humans = [m.content for m in msgs if isinstance(m, HumanMessage) and not _is_internal(m)]
        displays = [d for t in tool_texts if (d := _display(t))]
        sources = [*tool_texts, *[h for h in humans if isinstance(h, str)], *state.get("trusted", [])]
        repairs = state.get("repairs", 0)
        scope = ACTIVE_ACTION.get()
        saved = bool(scope and (scope.writes or scope.profile_changed)) or any(
            (_tool_result(t) or {}).get("changed") for t in tool_texts
        )
        span = trace.get_tracer("planmymeals").start_span("pmm.verify")
        verdict = guardrails.judge_reply(
            _text(last.content),
            sources,
            displays,
            list(state.get("notes", [])),
            can_repair=repairs < MAX_REPAIRS,
            saved=saved,
        )
        span.set_attribute("pmm.verify.rejected", bool(verdict.bad or verdict.false_claim))
        span.end()
        if verdict.false_claim and self.metrics:
            self.metrics.guardrail_events.labels("false_save_claim").inc()
        if verdict.bad:
            if self.metrics:
                self.metrics.guardrail_events.labels("unverified_figures").inc()
            log.warning(
                "unverified figures %s (%s)", verdict.bad, "retrying once" if verdict.repair else "fallback shown"
            )
        if verdict.repair:
            note = HumanMessage(content=verdict.repair, additional_kwargs={"internal": True})
            return {"messages": [note], "repairs": repairs + 1, "repair_pending": True}
        # Always emit the final text (same id: replaces the model's message).
        return {
            "messages": [AIMessage(content=verdict.reply, id=last.id)],
            "figures_unverified": verdict.bad,
            "repair_pending": False,
        }

    def _count_tool(self, tool: str, outcome: str) -> None:
        if self.metrics:
            self.metrics.tool_calls.labels(tool, outcome).inc()

    # ------------------------------------------------------------------ public API
    def _lock(self, user_id: str) -> asyncio.Lock:
        return self._locks.setdefault(user_id, asyncio.Lock())

    async def stream(
        self, user_id: str, message: str, history: Sequence[tuple[str, str]] = ()
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield UI events: tool_start, tool_end, card, replace, final. One in-flight turn per user.

        The answer text is sent once, after verification (`replace`): streaming it token by token would show text that
        the guardrail may still reject."""
        plan = guardrails.prepare_turn(message)
        if plan.refusal:  # crisis / disordered eating: a fixed, reviewed reply, no model call
            yield {"type": "token", "content": plan.refusal}
            yield {"type": "final", "reply": plan.refusal, "intent": plan.intent, "tools": []}
            return

        async with self._lock(user_id):
            ACTIVE_USER.set(user_id)
            ACTIVE_DEPS.set(self.deps)
            notes = list(plan.notes)
            if plan.conditions and (new := await self.deps.memory.remember_conditions(user_id, plan.conditions)):
                notes.append(
                    f"I've noted {ChatOrchestrator._condition_names(set(new))}. I won't build calorie plans while "
                    'that\'s on file; say "forget my conditions" to remove it.'
                )
            snapshot = await build_snapshot(user_id, self.deps)
            turns = fit_history([*history, ("user", message)])
            msgs = [HumanMessage(content=c) if r == "user" else AIMessage(content=c) for r, c in turns]
            trusted = [snapshot, *[c for r, c in turns if r == "assistant"]]  # earlier replies already passed the check
            state: AgentState = {"messages": msgs, "notes": notes, "snapshot": snapshot, "trusted": trusted}
            text, tools = "", []
            async for event in self.graph.astream_events(
                state, version="v2", config={"recursion_limit": RECURSION_LIMIT}
            ):
                kind, name = event.get("event"), event.get("name")
                if kind == "on_tool_start":
                    tools.append(name)
                    yield {"type": "tool_start", "tool": name, "label": TOOL_LABELS.get(name, name)}
                elif kind == "on_tool_end":
                    out = event["data"].get("output")
                    data = _tool_result(str(getattr(out, "content", out)))
                    if data and data.get("ok") and data.get("show", True) and data.get("display"):
                        yield {"type": "card", "tool": name, "text": data["display"]}
                    yield {"type": "tool_end", "tool": name}
                elif kind == "on_chain_end" and name == "verify_output":
                    result = event["data"].get("output") or {}
                    out_msgs = result.get("messages") or []
                    if not result.get("repair_pending") and out_msgs and isinstance(out_msgs[-1], AIMessage):
                        text = _text(out_msgs[-1].content)
                        yield {"type": "replace", "content": text}
            if not text.strip():
                text = 'Sorry, I didn\'t catch that. Say "help" to see what I can do.'
                yield {"type": "replace", "content": text}
            yield {
                "type": "final",
                "reply": text,
                "intent": tools[-1] if tools else "chat",
                "tools": tools,
                "title": next((TITLE_BY_TOOL[t] for t in tools if t in TITLE_BY_TOOL), None),
            }

    async def handle(self, user_id: str, message: str, history: Sequence[tuple[str, str]] = ()) -> ChatResult:
        """One-shot answer for the JSON endpoint and MCP: the message followed by the verified cards, as plain text."""
        reply, intent, cards = "", "chat", []
        async for ev in self.stream(user_id, message, history):
            if ev["type"] == "card":
                cards.append(ev["text"])
            elif ev["type"] == "final":
                reply, intent = ev["reply"], ev["intent"]
        return ChatResult("\n\n".join([reply, *cards]) if cards else reply, intent, None)
