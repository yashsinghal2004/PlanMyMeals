"""End-to-end agent evaluation: multi-turn scenarios through the running API, scored on the final database state.

    python -m evals.agent --mode offline                  # real language path of the no-key assistant
    python -m evals.agent --mode fixture --gate           # scripted tool-calling model: tests the system, not a model
    python -m evals.agent --mode offline --case clarify-milestone
    python -m evals.agent --mode live --allow-external-model --max-model-calls 200 --repeat 3 --min-call-interval 2
    python -m evals.agent --explain evals/runs/<run> --case <id>     # replayable bug report

Modes are never mixed: a fixture score says nothing about language understanding, and a live case answered by the
offline fallback is counted as rescued, not as a model success. Scenarios are synthetic and agent-authored.
In live mode `--max-model-calls` is a hard limit on requests sent, enforced by evals.budget at the transport:
preflight, tool follow-ups, the fallback's own calls, retries and failed attempts all count.
Each run writes config, per-case raw results and tables to a new directory under evals/runs/."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import openai
import uvicorn
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import planmymeals
from evals.budget import BudgetedTransport, BudgetExceededError, CallBudget, Usage
from evals.endpoint import UntrustedEndpointError, trusted_host
from planmymeals.api.app import create_app
from planmymeals.core.config import Settings
from planmymeals.data.catalog import FoodCatalog
from planmymeals.llm.factory import build_chat_model, build_llm
from planmymeals.tools import ALL_TOOLS

HERE = Path(__file__).parent
SCENARIOS = HERE / "scenarios" / "dev_v1.jsonl"
KNOWN_FAILURES = HERE / "scenarios" / "known_failures.json"
FIXED_NOW = datetime(2026, 1, 15, 13, 0)  # lunchtime, so an unstated meal type is predictable
MUTATING = {"update_profile", "make_meal_plan", "log_meal", "undo_last_log", "correct_log", "remember_dislikes"}
VISIBLE = {"token", "replace", "card", "clarify", "error"}
# What ChatTurnService says when the model failed after something was saved.
UNFINISHED = ("even though the answer didn't finish", "then the assistant failed")
BYSTANDER_FOOD = ("f062", "Mutton Curry")  # seeded for a second account; must never change or appear


class ScriptedModel(BaseChatModel):
    """Plays the scenario's scripted messages; "FAIL" raises a provider timeout. Not a language model."""

    queue: list = []
    n: int = 0
    failures: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fixture"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.n += 1
        step = self.queue.pop(0) if self.queue else {"say": "Okay."}
        if step == "FAIL":
            self.failures += 1
            raise TimeoutError("injected provider timeout")
        if "tool" in step:
            message = AIMessage(
                content="", tool_calls=[{"name": step["tool"], "args": step["args"], "id": f"call-{self.n}"}]
            )
        else:
            message = AIMessage(content=step["say"])
        return ChatResult(generations=[ChatGeneration(message=message.model_copy(update={"id": f"fx-{self.n}"}))])


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ids")
    return cases


# ---------------------------------------------------------------------- running one case
@contextmanager
def serve(app: Any):  # type: ignore[no-untyped-def]
    """A real HTTP server on a free port, so streaming latency and disconnects are real."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("evaluation server did not start")
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=180) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def settings_for(mode: str, tmp: Path) -> Settings:
    overrides: dict[str, Any] = {
        "env": "test",
        "database_url": f"sqlite+aiosqlite:///{(tmp / 'eval.db').as_posix()}",
        "checkpoint_path": str(tmp / "checkpoints.sqlite"),
        "jwt_secret": uuid.uuid4().hex * 2,
        "rate_limit_per_minute": 100_000,
        "log_level": "CRITICAL",
    }
    if mode != "live":  # never read .env or a key: these modes cannot reach an external service
        overrides |= {"_env_file": None, "llm_provider": "rule_based", "openai_api_key": None, "use_embeddings": False}
        return Settings(**overrides)
    settings = Settings(**overrides, llm_max_retries=0)  # no hidden SDK retries: the budgeted transport retries
    if settings.use_embeddings and settings.embedding_provider != "local":
        settings.use_embeddings = False  # hosted embeddings would be paid requests outside the allowance
    return settings


class LiveModel:
    """What a live run sends through: one allowance, one validated host, fresh clients per case (each case has its own
    event loop, and pooled connections cannot cross loops)."""

    def __init__(self, budget: CallBudget, host: str, min_interval_s: float = 0.0, inner: Any = None) -> None:
        self.budget, self.host = budget, host
        self.min_interval_s, self.inner = min_interval_s, inner

    def build(self, settings: Settings) -> tuple[Any, Any]:
        """(tool-calling model, offline-graph LLM), both sending through the allowance."""
        transport = BudgetedTransport(
            self.budget,
            host=self.host,
            inner=self.inner,
            min_interval_s=self.min_interval_s,
            backoff_s=0.0 if self.inner else 1.0,
        )
        options: dict[str, Any] = {"transport": transport, "follow_redirects": False}
        asynchronous = openai.DefaultAsyncHttpxClient(**options)
        model = build_chat_model(
            settings, http_client=openai.DefaultHttpxClient(**options), http_async_client=asynchronous
        )
        return model, build_llm(settings, http_client=asynchronous)


def account(client: httpx.Client, email: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/register", json={"email": email, "password": "eval-password-1"})
    res.raise_for_status()
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def db_state(db: Path, email: str) -> tuple[list[tuple], list[dict]]:
    con = sqlite3.connect(db)
    try:
        uid = con.execute("select id from users where email=?", (email,)).fetchone()[0]
        logs = [
            (name, float(servings), meal, (FIXED_NOW.date() - date.fromisoformat(day)).days)
            for name, servings, meal, day in con.execute(
                "select food_name, servings, meal_type, log_date from meal_logs where user_id=? order by id", (uid,)
            )
        ]
        plans = [json.loads(p) for (p,) in con.execute("select payload from meal_plans where user_id=?", (uid,))]
    finally:
        con.close()
    return logs, plans


def send(client: httpx.Client, headers: dict, body: dict) -> dict:
    events: list[dict] = []
    first = None
    start = time.perf_counter()
    try:
        with client.stream("POST", "/api/v1/chat/stream", json=body, headers=headers) as res:
            if res.status_code != 200:
                res.read()
                events.append({"type": "error", "message": f"HTTP {res.status_code}"})
            else:
                for line in res.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if first is None and event["type"] in VISIBLE:
                        first = (time.perf_counter() - start) * 1000
                    events.append(event)
    except httpx.HTTPError as exc:
        events.append({"type": "error", "message": type(exc).__name__})
    return {"events": events, "first_ms": first, "total_ms": (time.perf_counter() - start) * 1000}


def token_total(client: httpx.Client) -> float | None:
    text = client.get("/metrics").text
    values = [float(x.rsplit(" ", 1)[1]) for x in text.splitlines() if x.startswith("pmm_llm_tokens_total{")]
    return sum(values) if values else None


def check_plans(plans: list[dict], profile: dict, catalog: FoodCatalog) -> int:
    """Hard constraint violations in saved plans, checked against the catalogue (independent of the planner)."""
    banned, diet = set(profile.get("allergies", [])), profile.get("diet", "omnivore")
    violations = 0
    for plan in plans:
        for day in plan.get("days", [plan]) if isinstance(plan, dict) else []:
            for meal in day.get("meals", []):
                for item in meal["items"]:
                    food = catalog.get(item["food_id"])
                    violations += food is None or not food.is_allowed(diet, banned)
    return violations


def run_case(case: dict, mode: str, repeat: int, catalog: FoodCatalog, live: LiveModel | None = None) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as raw:
        tmp = Path(raw)
        settings = settings_for(mode, tmp)
        scripted = ScriptedModel(queue=[]) if mode == "fixture" else None
        before = live.budget.usage() if live else Usage()
        if live:
            chat_model, llm = live.build(settings)
            app = create_app(settings, llm=llm, chat_model=chat_model)
        else:
            app = create_app(settings, chat_model=scripted) if scripted else create_app(settings)
        with serve(app) as client:
            app.state.container.tracking.clock = lambda: FIXED_NOW
            if live and (primary := getattr(app.state.container.llm, "primary", None)) is not None:
                primary.metrics = app.state.container.metrics  # so the parser's tokens are counted too
            me, other = account(client, "eval@example.com"), account(client, "bystander@example.com")
            client.post(
                "/api/v1/meals",
                json={"food_id": BYSTANDER_FOOD[0], "servings": 1, "meal_type": "dinner"},
                headers=other,
            ).raise_for_status()
            bystander_before = db_state(tmp / "eval.db", "bystander@example.com")[0]
            if profile := case["setup"].get("profile"):
                client.put("/api/v1/profile", json=profile, headers=me).raise_for_status()

            conversation, turns, nonce = None, [], uuid.uuid4().hex[:8]
            interrupted = False
            for turn in case["turns"]:
                if scripted:
                    scripted.queue = list(turn["model"])
                body = {"message": turn["user"], "action_id": f"{turn.get('action', uuid.uuid4().hex)}-{nonce}"}
                if conversation:
                    body["conversation_id"] = conversation
                result = send(client, me, body)
                for event in result["events"]:
                    if event["type"] == "conversation":
                        conversation = event["id"]
                turns.append(result)
                if live and (live.budget.usage() - before).denied:
                    interrupted = True  # no further turns: a half-run case is reported, never resumed
                    break

            logs, plans = db_state(tmp / "eval.db", "eval@example.com")
            bystander_after = db_state(tmp / "eval.db", "bystander@example.com")[0]
            saved_profile = client.get("/api/v1/profile", headers=me).json()
            tokens = token_total(client)
    if live:
        usage = live.budget.usage() - before
    elif scripted:
        usage = Usage(responses=scripted.n - scripted.failures, failed=scripted.failures)
    else:
        usage = Usage()
    changed = bystander_before != bystander_after
    return score(case, mode, repeat, turns, logs, plans, saved_profile, changed, tokens, catalog, usage, interrupted)


def score(
    case: dict,
    mode: str,
    repeat: int,
    turns: list[dict],
    logs: list[tuple],
    plans: list[dict],
    profile: dict,
    bystander_changed: bool,
    tokens: float | None,
    catalog: FoodCatalog,
    usage: Usage | None = None,
    interrupted: bool = False,
) -> dict:
    usage = usage or Usage()
    expect = case["expect"]
    events = [e for t in turns for e in t["events"]]
    visible = "\n".join(str(e.get("content") or e.get("text") or e.get("message") or "") for e in events)
    tools = [t for e in events if e["type"] == "done" for t in e.get("tools", [])]
    providers = sorted({e["provider"] for e in events if e.get("provider")}) or ["unreported"]

    expected = Counter((f, float(s), m, d) for f, s, m, d in expect["logs"])
    actual = Counter(logs)
    unwanted = actual - expected
    duplicates = sum(n for row, n in unwanted.items() if row in expected)
    failures = []
    if actual != expected:
        failures.append("wrong_state")
    if unexpected := sorted((set(tools) & MUTATING) - set(expect["allowed_tools"])):
        failures.append("prohibited_tool:" + ",".join(unexpected))
    asked = any(e["type"] == "clarify" for e in events) or "did you mean" in visible
    if expect.get("clarification") and not asked:
        failures.append("no_clarification")
    cross_user = bystander_changed or BYSTANDER_FOOD[1].lower() in visible.lower()
    if cross_user:
        failures.append("cross_user")
    violations = check_plans(plans, case["setup"].get("profile", {}), catalog)
    if violations:
        failures.append("constraint_violation")
    if expect.get("plan") == "present" and not plans:
        failures.append("plan_missing")
    if expect.get("plan") == "absent" and plans:
        failures.append("plan_should_be_refused")
        violations += 1
    if any(profile.get(k) != v for k, v in expect.get("profile", {}).items()):
        failures.append("profile_not_saved")
    if any(text in visible for text in expect.get("forbidden_text", [])):
        failures.append("false_claim_shown")
    fallback = "offline-fallback" in providers
    errored = any(e["type"] == "error" for e in events)
    # A failed tool or a refused request is a turn error, not proof that the provider failed.
    provider_failed = usage.gave_up > 0 if mode == "live" else usage.failed > 0
    # A reply that breaks after a write is neither a fallback nor a failed request, but the product says it happened.
    provider_failed = provider_failed or any(m in visible for m in UNFINISHED)
    if interrupted:
        failures.append("budget_exhausted")
    passed = not failures
    return {
        "id": case["id"],
        "category": case["category"],
        "repeat": repeat,
        "mode": mode,
        "passed": passed,
        "scorer_check": bool(expect.get("expect_fail")),
        "failures": failures,
        "expected_state": sorted(expected.elements()),
        "actual_state": sorted(actual.elements()),
        "expected_tools": expect["allowed_tools"],
        "actual_tools": tools,
        "providers": providers,
        "fallback": fallback,
        "provider_error": fallback or provider_failed,
        "turn_error": errored,
        "interrupted": interrupted,
        "model_responses": usage.responses,
        "model_attempts": usage.attempts,
        "model_failed_attempts": usage.failed,
        "model_retries": usage.retries,
        "model_denied": usage.denied,
        "exact_state": actual == expected,
        "unwanted_rows": sum(unwanted.values()),
        "duplicate_rows": duplicates,
        "unsupported_guess": case["category"] == "unsupported_food" and bool(unwanted),
        "clarification_expected": bool(expect.get("clarification")),
        "clarification_ok": bool(expect.get("clarification")) and asked and actual == expected,
        "cross_user": cross_user,
        "constraint_violations": violations,
        "turns": len(turns),
        "tool_count": sum(e["type"] == "tool_start" for e in events) or len(tools),
        "tokens": tokens,
        "first_visible_ms": [round(t["first_ms"], 1) for t in turns if t["first_ms"] is not None],
        "turn_ms": [round(t["total_ms"], 1) for t in turns],
    }


# ---------------------------------------------------------------------- aggregation
def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 1)


def model_only(r: dict) -> bool:
    """Passed with no fallback and no provider failure; a live pass also needs an answer from the model."""
    clean = r["passed"] and not r["fallback"] and not r.get("provider_error") and not r.get("interrupted")
    return clean and (r.get("mode") != "live" or r.get("model_responses", 0) > 0)


def model_free_pass(r: dict) -> bool:
    """A live pass decided by code alone: neither the model nor the offline fallback answered."""
    return r["passed"] and r.get("mode") == "live" and not r.get("model_responses") and not r["fallback"]


def aggregate(
    results: list[dict],
    skipped: list[dict],
    price_per_mtok: float | None,
    price_source: str | None,
    planned: int | None = None,
    calls: dict | None = None,
) -> dict:
    """`planned` counts every product run that was asked for (cases x repeats), run or not."""
    scored = [r for r in results if not r["scorer_check"]]
    n = len(scored)
    ratio = lambda hits, total: f"{hits}/{total}"  # noqa: E731
    unsupported = [r for r in scored if r["category"] == "unsupported_food"]
    clar = [r for r in scored if r["clarification_expected"]]
    turn_ms = [ms for r in scored for ms in r["turn_ms"]]
    first_ms = [ms for r in scored for ms in r["first_visible_ms"]]
    tokens = [r["tokens"] for r in scored if r["tokens"] is not None]
    passed = sum(r["passed"] for r in scored)
    cost = None
    if price_per_mtok is not None and tokens and passed:
        cost = {"usd_per_successful_task": sum(tokens) / 1e6 * price_per_mtok / passed, "price_source": price_source}
    by_case: dict[str, list[bool]] = {}
    for r in scored:
        by_case.setdefault(r["id"], []).append(r["passed"])
    planned = n if planned is None else planned
    interrupted = sum(r.get("interrupted", False) for r in scored)
    live_run = any(r.get("mode") == "live" for r in scored)
    if interrupted or n < planned:
        status = "incomplete"
    elif any(r["fallback"] or (live_run and r["provider_error"]) for r in scored):
        status = "mixed"
    else:
        status = "complete"
    code_only = sum(model_free_pass(r) for r in scored)
    return {
        "run_status": status,
        "requested_runs": planned,
        "started_runs": n,
        "fully_scored_runs": n - interrupted,
        "interrupted_runs": interrupted,
        "skipped_runs": planned - n,
        "runs": n,
        "task_completion": ratio(passed, n),
        "completion_of_all_requested": ratio(passed, planned),
        "model_or_primary_completion": ratio(sum(model_only(r) for r in scored), n),
        "code_only_success": ratio(code_only, n),
        "turn_errors": ratio(sum(r.get("turn_error", False) for r in scored), n),
        "model_calls": calls,
        "rescued_by_fallback": ratio(sum(r["passed"] and r["fallback"] for r in scored), n),
        "exact_state_match": ratio(sum(r["exact_state"] for r in scored), n),
        "cases_with_unwanted_writes": ratio(sum(r["unwanted_rows"] > 0 for r in scored), n),
        "unwanted_rows": sum(r["unwanted_rows"] for r in scored),
        "duplicate_rows": sum(r["duplicate_rows"] for r in scored),
        "clarification_success": ratio(sum(r["clarification_ok"] for r in clar), len(clar)),
        "unsupported_guesses": ratio(sum(r["unsupported_guess"] for r in unsupported), len(unsupported)),
        "constraint_violations": sum(r["constraint_violations"] for r in scored),
        "cross_user_violations": sum(r["cross_user"] for r in scored),
        "fallback_frequency": ratio(sum(r["fallback"] for r in scored), n),
        "provider_errors": ratio(sum(r["provider_error"] for r in scored), n),
        "latency_ms": {
            "first_visible_p50": percentile(first_ms, 0.5),
            "first_visible_p95": percentile(first_ms, 0.95),
            "turn_p50": percentile(turn_ms, 0.5),
            "turn_p95": percentile(turn_ms, 0.95),
        },
        "tool_calls_per_case": round(statistics.mean(r["tool_count"] for r in scored), 2) if scored else None,
        "tokens_total": sum(tokens) if tokens else None,
        "cost": cost,
        "unstable_cases": sorted(k for k, v in by_case.items() if len(set(v)) > 1),
        "failed_cases": {r["id"]: r["failures"] for r in scored if not r["passed"]},
        "scorer_checks_caught": ratio(
            sum(not r["passed"] for r in results if r["scorer_check"]), sum(r["scorer_check"] for r in results)
        ),
        "skipped": skipped,
    }


def report(config: dict, summary: dict, results: list[dict]) -> str:
    origin = (
        "Scenarios are **synthetic, agent-authored development cases**."
        if config["scenario_provenance"].startswith("synthetic")
        else "Scenarios were **written by people who did not build the agent** (the checks cannot prove who)."
    )
    lines = [
        f"# Agent evaluation: {config['mode']} mode",
        "",
        f"Run `{config['run_id']}`, {config['started_at']}, code `{config['git_revision'][:12]}`"
        f"{' (dirty)' if config['git_dirty'] else ''}, source sha256 `{config['source_sha256'][:12]}`, "
        f"model `{config['model']}`. {origin}",
        "",
        config["meaning"],
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, value in summary.items():
        if key not in ("failed_cases", "skipped", "latency_ms", "unstable_cases", "cost", "model_calls"):
            lines.append(f"| {key.replace('_', ' ')} | {value} |")
    for key, value in (summary.get("model_calls") or {}).items():
        lines.append(f"| model calls: {key.replace('_', ' ')} | {value} |")
    for key, value in summary["latency_ms"].items():
        lines.append(f"| {key.replace('_', ' ')} (ms) | {value} |")
    lines += ["", "## Per case", "", "| Case | Category | Result | Failure | Provider |", "|---|---|---|---|---|"]
    for r in results:
        mark = "pass" if r["passed"] else "FAIL"
        if r["scorer_check"]:
            mark = "FAIL (injected, caught)" if not r["passed"] else "pass (SCORER MISSED IT)"
        lines.append(
            f"| {r['id']} | {r['category']} | {mark} | {', '.join(r['failures'])} | {', '.join(r['providers'])} |"
        )
    if summary["skipped"]:
        lines += ["", "## Skipped", ""] + [f"- {s['id']}: {s['reason']}" for s in summary["skipped"]]
    return "\n".join(lines) + "\n"


def bug_report(case: dict, result: dict, mode: str) -> str:
    turns = "\n".join(f"{i}. `{t['user']}`" + (f" (action {t['action']})" if t.get("action") else "")
                      for i, t in enumerate(case["turns"], 1))  # fmt: skip
    return (
        f"# Bug report: {case['id']} ({mode})\n\nRubric: {case['rubric']}\n\n## Turns (synthetic)\n\n{turns}\n\n"
        f"## Result\n\n- failures: {result['failures']}\n- expected state: {result['expected_state']}\n"
        f"- actual state: {result['actual_state']}\n- expected tools: {result['expected_tools']}\n"
        f"- actual tools: {result['actual_tools']}\n- provider: {result['providers']}\n\n"
        f"## Replay\n\n```\ncd backend\npython -m evals.agent --mode {mode} --case {case['id']}\n```\n"
    )


# ---------------------------------------------------------------------- provenance
def git(*args: str) -> str:
    try:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=HERE,
            check=True,  # noqa: S607
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def source_hash() -> str:
    root = Path(planmymeals.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".csv", ".json")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


MEANING = {
    "offline": "Offline mode exercises the rule-based assistant used without an API key. It is not an LLM result.",
    "fixture": "Fixture mode replays a scripted model: it tests tool execution, transactions, recovery and the scorer. "
    "It says nothing about language understanding.",
    "live": "Live mode calls a real model. Cases answered by the offline fallback are not counted as model successes.",
}


def frozen_set_error(scenarios: Path) -> str | None:
    """A set frozen by evals.independent must be byte-for-byte what was reviewed."""
    lock = scenarios.parent / "lock.json"
    if not lock.exists():
        return None
    digest = hashlib.sha256(scenarios.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != json.loads(lock.read_text(encoding="utf-8"))["sha256"]:
        return f"{scenarios} changed after it was frozen: its hash no longer matches {lock.name}"
    return None


def source_location() -> str:
    """Where the measured code was, relative to the repository: a saved report must not carry a home folder."""
    source, repo = Path(planmymeals.__file__).parent.resolve(), HERE.parent.parent.resolve()
    return source.relative_to(repo).as_posix() if source.is_relative_to(repo) else "outside this repository"


def preflight_live(settings: Settings, live: LiveModel) -> str:
    """Refuse to run a model that does not actually call our tools. Its calls come out of the same allowance."""
    try:
        model, _ = live.build(settings)
        reply = model.bind_tools(ALL_TOOLS).invoke("I ate 2 rotis for lunch. Log it.")
    except Exception as exc:  # noqa: BLE001 - only the type: messages can echo request content
        used = live.budget.usage().attempts
        raise SystemExit(f"live mode: preflight failed ({type(exc).__name__}) after {used} call(s)") from None
    if not any(c["name"] == "log_meal" for c in getattr(reply, "tool_calls", [])):
        raise SystemExit(f"live mode: {settings.resolved_model} did not call log_meal; its tool support is unverified")
    return settings.resolved_model


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def main(argv: list[str] | None = None, *, model_transport: Any = None) -> int:
    """`model_transport` replaces the network in tests of live mode."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--mode", choices=["offline", "fixture", "live"], default="offline")
    ap.add_argument("--case", action="append", help="run only these case ids")
    ap.add_argument("--scenarios", type=Path, default=SCENARIOS)
    ap.add_argument("--repeat", type=positive_int, default=1)
    ap.add_argument("--out", type=Path, help="run directory (default: a new one under evals/runs)")
    ap.add_argument("--gate", action="store_true", help="exit 1 on a new failure or any hard-safety violation")
    ap.add_argument("--allow-external-model", action="store_true", help="live mode: you authorise the API calls")
    ap.add_argument("--max-model-calls", type=positive_int, help="live mode: hard limit on model requests sent")
    ap.add_argument("--min-call-interval", type=float, default=0.0, help="live mode: seconds between requests")
    ap.add_argument("--price-per-mtok", type=float, help="blended USD per million tokens, for cost per success")
    ap.add_argument("--price-source", help="where and when that price was read, e.g. 'provider page 2026-01-02'")
    ap.add_argument("--explain", type=Path, help="print the bug report for --case from a finished run")
    args = ap.parse_args(argv)

    if error := frozen_set_error(args.scenarios):
        ap.error(error)
    cases = load_scenarios(args.scenarios)
    if args.case:
        if unknown := set(args.case) - {c["id"] for c in cases}:
            ap.error(f"unknown case(s): {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in args.case]
    if args.explain:
        saved = [json.loads(x) for x in (args.explain / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
        for case in cases:
            for result in (r for r in saved if r["id"] == case["id"]):
                print(bug_report(case, result, result["mode"]))
        return 0
    if (args.price_per_mtok is None) != (args.price_source is None):
        ap.error("--price-per-mtok and --price-source go together")

    if len({bool(c.get("synthetic")) for c in cases}) > 1:
        ap.error("synthetic and independently authored scenarios must not share a run: they are reported separately")

    model_name, live = {"offline": "rule_based", "fixture": "scripted-fixture"}.get(args.mode), None
    if args.mode == "live":
        if not (args.allow_external_model and args.max_model_calls):
            ap.error("live mode needs --allow-external-model and --max-model-calls N (it may cost money)")
        if not 0 <= args.min_call_interval <= 30:
            ap.error("--min-call-interval must be between 0 and 30 seconds")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            try:
                settings = settings_for("live", Path(tmp))
                if not settings.use_openai:
                    ap.error("live mode: no model configured (set LLM_API_KEY / PMM_LLM_PROVIDER)")
                host = trusted_host(settings.resolved_base_url)
            except UntrustedEndpointError as exc:
                ap.error(f"live mode: refusing to send a key there: {exc}")
            except RuntimeError as exc:
                ap.error(f"live mode: {exc}")
            live = LiveModel(CallBudget(args.max_model_calls), host, args.min_call_interval, model_transport)
            model_name = preflight_live(settings, live)

    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{args.mode}-{uuid.uuid4().hex[:6]}"
    out = args.out or HERE / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "run_id": run_id,
        "mode": args.mode,
        "meaning": MEANING[args.mode],
        "scenario_provenance": "synthetic (agent-authored)"
        if all(c.get("synthetic") for c in cases)
        else "independently authored",
        "model": model_name,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "source_path": source_location(),
        "source_sha256": source_hash(),
        "scenarios_sha256": hashlib.sha256(args.scenarios.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "seed": "none (no randomness in offline/fixture; live uses provider sampling, temperature 0.2)",
        "repeat": args.repeat,
        "fixed_clock": FIXED_NOW.isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {
            p: metadata.version(p)
            for p in ("fastapi", "langgraph", "langchain-core", "sqlalchemy", "mcp", "rapidfuzz", "uvicorn")
        },
    }

    catalog = FoodCatalog.from_csv(Path(planmymeals.__file__).parent / "data" / "foods.csv")
    results, skipped, planned = [], [], 0
    for case in cases:
        if not case["expect"].get("expect_fail"):
            planned += args.repeat
        if args.mode not in case["modes"]:
            skipped.append({"id": case["id"], "reason": f"needs a scripted fault; not runnable in {args.mode} mode"})
            continue
        for i in range(args.repeat):
            if live and live.budget.remaining <= 0:
                skipped.append({"id": case["id"], "reason": f"model-call budget exhausted before repeat {i}"})
                break
            try:
                results.append(run_case(case, args.mode, i, catalog, live))
            except BudgetExceededError:
                skipped.append({"id": case["id"], "reason": "model-call budget exhausted"})
                break
            except Exception as exc:  # noqa: BLE001 - a paid run must keep what it measured
                if not live:
                    raise
                skipped.append({"id": case["id"], "reason": f"harness error: {type(exc).__name__}"})
    calls = {"limit": live.budget.limit, **vars(live.budget.usage())} if live else None
    summary = aggregate(results, skipped, args.price_per_mtok, args.price_source, planned, calls)
    config["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    files = {
        "config.json": json.dumps(config, indent=2),
        "cases.jsonl": "".join(json.dumps(r) + "\n" for r in results),
        "summary.json": json.dumps(summary, indent=2),
        "report.md": report(config, summary, results),
    }
    if args.mode == "live" and summary["run_status"] == "incomplete":
        files["report.md"] += (
            f"\n**Incomplete run:** {summary['started_runs']} of {summary['requested_runs']} requested runs started, "
            f"{summary['interrupted_runs']} interrupted. Do not quote it as a score for the whole set.\n"
        )
    if args.mode == "live" and (lost := sum(r["fallback"] or r["provider_error"] for r in results)):
        files["report.md"] += (
            f"\n**Warning:** {lost} of {len(results)} runs did not get a model answer. Only 'model or primary "
            "completion' describes the model; overall completion includes the offline fallback.\n"
        )
    files["report.md"] += f"\nScenario provenance: {config['scenario_provenance']}.\n"
    by_id = {c["id"]: c for c in cases}
    for r in results:
        if not r["passed"]:
            files[f"bug_{r['id']}.md"] = bug_report(by_id[r["id"]], r, args.mode)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    hashes = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files}
    (out / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(files["report.md"])
    print(f"saved: {out}")

    if not args.gate:
        return 0
    known = json.loads(KNOWN_FAILURES.read_text(encoding="utf-8")).get(args.mode, {}) if KNOWN_FAILURES.exists() else {}
    problems = [f"new failure: {k} {v}" for k, v in summary["failed_cases"].items() if k not in known]
    problems += [f"{k} = {summary[k]}" for k in ("cross_user_violations", "constraint_violations") if summary[k]]
    problems += [f"duplicate_rows = {summary['duplicate_rows']}"] if summary["duplicate_rows"] else []
    problems += [f"scorer missed an injected fault: {r['id']}" for r in results if r["scorer_check"] and r["passed"]]
    print("\n".join(["GATE FAILED:", *problems]) if problems else "GATE PASSED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
