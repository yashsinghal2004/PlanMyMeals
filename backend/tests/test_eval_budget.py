"""The live eval's hard call limit, retries and scoring, against a fake OpenAI-compatible transport. No network."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from evals import agent
from evals.budget import BudgetedTransport, BudgetExceededError, CallBudget, RedirectRefusedError, UntrustedHostError
from evals.budget import httpx as sdk_httpx
from evals.endpoint import UntrustedEndpointError, trusted_host

HOST = "api.openai.com"
ROTI = ("log_meal", {"items": [{"name": "roti", "quantity": 2, "meal_type": "lunch"}]})


def completion(request: Any, *, say: str = "", tool: tuple[str, dict] | None = None, cut: bool = False) -> Any:
    """A chat completion, streamed or not, as the request asked for it."""
    calls = None
    if tool:
        function = {"name": tool[0], "arguments": json.dumps(tool[1])}
        calls = [{"index": 0, "id": "call-1", "type": "function", "function": function}]
    base = {"id": "x", "created": 0, "model": "fake"}
    finish = "tool_calls" if tool else "stop"
    message = {"role": "assistant", "content": say, **({"tool_calls": calls} if calls else {})}
    if not json.loads(request.content).get("stream"):
        choice = {"index": 0, "message": message, "finish_reason": finish}
        return sdk_httpx.Response(200, json={**base, "object": "chat.completion", "choices": [choice]})

    def chunk(delta: dict, reason: str | None = None) -> bytes:
        body = {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]}
        body["choices"][0]["finish_reason"] = reason
        return f"data: {json.dumps(body)}\n\n".encode()

    class Stream(sdk_httpx.SyncByteStream, sdk_httpx.AsyncByteStream):
        def __iter__(self):  # type: ignore[no-untyped-def]
            yield chunk(message)
            if cut:
                raise sdk_httpx.RemoteProtocolError("stream cut")
            yield chunk({}, finish)
            yield b"data: [DONE]\n\n"

        async def __aiter__(self):  # type: ignore[no-untyped-def]
            for part in self:
                yield part

    return sdk_httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())


class FakeProvider(sdk_httpx.MockTransport):
    """Answers from a script; an entry is a dict for `completion`, a status code, or an exception to raise."""

    def __init__(self, *script: Any) -> None:
        self.script = deque(script)
        self.seen: list[Any] = []
        super().__init__(self.answer)

    def answer(self, request: Any) -> Any:
        self.seen.append(request)
        step = self.script.popleft() if self.script else {"say": "Okay."}
        if isinstance(step, Exception):
            raise step
        if isinstance(step, int):
            return sdk_httpx.Response(step, headers={"retry-after": "0"}, json={"error": {"message": "no"}})
        if step == "garbage":
            return sdk_httpx.Response(200, content=b"<html>not a completion</html>")
        return completion(request, **step)


PREFLIGHT = {"tool": ROTI}


@pytest.fixture
def live_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # never read backend/.env
    for name in ("PMM_LLM_BASE_URL", "PMM_LLM_MODEL", "PMM_EVAL_ALLOWED_HOSTS", "PMM_USE_EMBEDDINGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PMM_LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    return tmp_path


def run_live(tmp_path, provider: FakeProvider, limit: int, *cases: str, repeat: int = 1) -> tuple[dict, list[dict]]:
    out = tmp_path / "run"
    argv = ["--mode", "live", "--allow-external-model", "--max-model-calls", str(limit), "--out", str(out)]
    argv += ["--repeat", str(repeat)] + [x for c in cases for x in ("--case", c)]
    agent.main(argv, model_transport=provider)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (out / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    return summary, rows


@pytest.mark.parametrize("limit", [1, 2])
def test_a_multi_tool_turn_cannot_exceed_the_limit(live_env, limit):
    provider = FakeProvider(PREFLIGHT, {"tool": ROTI}, {"tool": ("get_progress", {})}, {"say": "Done."})
    summary, rows = run_live(live_env, provider, limit, "log-roti", "log-egg")
    assert len(provider.seen) == limit
    assert summary["model_calls"]["attempts"] == limit
    assert summary["run_status"] == "incomplete"
    assert summary["model_or_primary_completion"].startswith("0/")
    assert summary["completion_of_all_requested"].endswith("/2")
    if limit == 1:  # preflight used it all: nothing was started
        assert rows == []
        assert summary["started_runs"] == 0 and summary["skipped_runs"] == 2
    else:  # the tool ran, then its follow-up was refused: interrupted, with the write on record
        (row,) = rows
        assert row["interrupted"] and not row["passed"] and "budget_exhausted" in row["failures"]
        assert row["model_denied"] >= 1
        assert [x[0] for x in row["actual_state"]] == ["Plain Roti"]
        assert summary["interrupted_runs"] == 1 and summary["skipped_runs"] == 1


def test_a_retry_is_counted_and_a_clean_run_is_model_only(live_env):
    provider = FakeProvider(PREFLIGHT, 429, {"tool": ROTI}, {"say": "Done."})
    summary, (row,) = run_live(live_env, provider, 10, "log-roti")
    assert row["passed"] and row["model_retries"] == 1 and row["model_failed_attempts"] == 1
    assert row["model_attempts"] == 3 and row["model_responses"] == 2 and not row["provider_error"]
    assert summary["model_calls"]["attempts"] == 4 == len(provider.seen)
    assert summary["model_or_primary_completion"] == "1/1" and summary["run_status"] == "complete"


@pytest.mark.parametrize(
    "failure",
    [
        [sdk_httpx.ReadTimeout("slow")] * 3,
        [429, 429, 429],
        [{"say": "I will", "cut": True}],
        ["garbage"],
        [401],
    ],
    ids=["timeout", "rate-limit", "partial-stream", "malformed", "unauthorised"],
)
def test_provider_failures_become_labelled_fallbacks_not_model_successes(live_env, failure):
    # the offline fallback asks the provider for its analysis too: fail that as well
    provider = FakeProvider(PREFLIGHT, *failure, 401, 401, 401)
    summary, (row,) = run_live(live_env, provider, 20, "log-roti")
    assert row["fallback"] and row["provider_error"]
    assert summary["model_or_primary_completion"] == "0/1" and summary["run_status"] == "mixed"
    assert summary["model_calls"]["attempts"] == len(provider.seen)
    assert len(row["actual_state"]) <= 1  # never written twice


def test_a_provider_failure_after_a_write_is_not_replayed(live_env):
    provider = FakeProvider(PREFLIGHT, {"tool": ROTI}, 401)
    _, (row,) = run_live(live_env, provider, 10, "log-roti")
    assert [x[0] for x in row["actual_state"]] == ["Plain Roti"]
    assert row["provider_error"] and len(provider.seen) == 3


@pytest.mark.parametrize("step", [500, 401, sdk_httpx.ConnectError("down"), {"say": "no tool"}, 302])
def test_a_failed_preflight_stops_before_any_case(live_env, step):
    provider = FakeProvider(step, step, step, step)
    with pytest.raises(SystemExit, match="live mode"):
        run_live(live_env, provider, 2, "log-roti")
    assert 1 <= len(provider.seen) <= 2
    assert not (live_env / "run").exists()


def test_concurrent_attempts_share_one_allowance():
    budget, sent, gate = CallBudget(5), [], threading.Barrier(20)
    inner = sdk_httpx.MockTransport(lambda r: (sent.append(r), sdk_httpx.Response(200))[1])
    transport = BudgetedTransport(budget, host=HOST, inner=inner)

    def one() -> bool:
        gate.wait()
        try:
            transport.handle_request(sdk_httpx.Request("POST", f"https://{HOST}/v1/chat/completions"))
            return True
        except BudgetExceededError:
            return False

    with ThreadPoolExecutor(20) as pool:
        ok = sum(pool.map(lambda _: one(), range(20)))
    assert ok == 5 == len(sent) and budget.usage().denied == 15

    async def many() -> list[Any]:
        request = sdk_httpx.Request("POST", f"https://{HOST}/v1/chat/completions")
        calls = [transport.handle_async_request(request) for _ in range(3)]
        return await asyncio.gather(*calls, return_exceptions=True)

    assert all(isinstance(r, BudgetExceededError) for r in asyncio.run(many())) and len(sent) == 5


def test_redirects_and_other_hosts_are_refused():
    inner = sdk_httpx.MockTransport(lambda r: sdk_httpx.Response(307, headers={"location": "https://evil.example/"}))
    transport = BudgetedTransport(CallBudget(3), host=HOST, inner=inner)
    with pytest.raises(RedirectRefusedError):
        transport.handle_request(sdk_httpx.Request("POST", f"https://{HOST}/v1/x"))
    with pytest.raises(UntrustedHostError):
        transport.handle_request(sdk_httpx.Request("POST", "https://evil.example/v1/x"))
    assert transport.budget.usage().attempts == 1


def test_requests_are_paced():
    waits: list[float] = []
    now = [100.0]
    transport = BudgetedTransport(
        CallBudget(3),
        host=HOST,
        inner=sdk_httpx.MockTransport(lambda r: sdk_httpx.Response(200)),
        min_interval_s=2.0,
        clock=lambda: now[0],
        sleep=waits.append,
    )
    for _ in range(3):
        transport.handle_request(sdk_httpx.Request("GET", f"https://{HOST}/"))
    assert waits == [0.0, 2.0, 4.0]


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "many"])
@pytest.mark.parametrize("flag", ["--max-model-calls", "--repeat"])
def test_limits_must_be_positive_whole_numbers(live_env, flag, value):
    provider = FakeProvider()
    argv = ["--mode", "live", "--allow-external-model", "--max-model-calls", "5", flag, value]
    with pytest.raises(SystemExit) as exit_:
        agent.main(argv, model_transport=provider)
    assert exit_.value.code == 2 and provider.seen == []


def test_no_key_and_untrusted_endpoints_stop_before_any_request(live_env, monkeypatch, capsys):
    provider = FakeProvider()
    argv = ["--mode", "live", "--allow-external-model", "--max-model-calls", "5"]
    monkeypatch.setenv("PMM_LLM_BASE_URL", "https://attacker.example/v1")
    with pytest.raises(SystemExit):
        agent.main(argv, model_transport=provider)
    assert "refusing to send a key" in capsys.readouterr().err
    monkeypatch.delenv("PMM_LLM_BASE_URL")
    for name in ("LLM_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY", "PMM_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit):
        agent.main(argv, model_transport=provider)
    assert provider.seen == []


@pytest.mark.parametrize(
    "url",
    [
        "http://api.openai.com/v1",
        "https://api.openai.com.evil.example/v1",
        "https://evil.example/api.openai.com",
        "https://api.openai.com@evil.example/v1",
        "https://user:pw@api.openai.com/v1",
        "https://api.openai.com:8443/v1",
        "https://api.openai.com/v1?next=x",
        "https://api.openai.com\\@evil.example",
        "file:///etc/passwd",
        "api.openai.com",
    ],
)
def test_untrusted_base_urls_are_denied(url, monkeypatch):
    monkeypatch.delenv("PMM_EVAL_ALLOWED_HOSTS", raising=False)
    with pytest.raises(UntrustedEndpointError):
        trusted_host(url)


def test_trusted_base_urls(monkeypatch):
    monkeypatch.delenv("PMM_EVAL_ALLOWED_HOSTS", raising=False)
    assert trusted_host(None) == HOST
    assert trusted_host("https://api.groq.com/openai/v1") == "api.groq.com"
    assert trusted_host("http://127.0.0.1:11434/v1") == "127.0.0.1"
    with pytest.raises(UntrustedEndpointError):
        trusted_host("http://127.0.0.1:11434/v1", allow_loopback=False)
    monkeypatch.setenv("PMM_EVAL_ALLOWED_HOSTS", "gateway.internal")
    assert trusted_host("https://gateway.internal/v1") == "gateway.internal"


def test_summary_matches_a_hand_worked_fixture():
    def row(i: str, passed: bool, **over: Any) -> dict:
        base = dict(
            id=i, category="logging", mode="live", passed=passed, scorer_check=False, failures=[] if passed else ["x"],
            fallback=False, provider_error=False, turn_error=False, interrupted=False, model_responses=1,
            exact_state=passed, unwanted_rows=0, duplicate_rows=0, clarification_expected=False, clarification_ok=False,
            cross_user=False, constraint_violations=0, turn_ms=[10.0], first_visible_ms=[5.0], tokens=None,
            tool_count=1, unsupported_guess=False,
        )  # fmt: skip
        return {**base, **over}

    rows = [
        row("model", True),
        row("code", True, model_responses=0),
        row("rescued", True, fallback=True, provider_error=True, model_responses=0),
        row("cut", False, interrupted=True),
        row("wrong", False),
        row("tool-error", True, turn_error=True),
        row("self-check", False, scorer_check=True),
    ]
    got = agent.aggregate(rows, [{"id": "s", "reason": "budget"}], None, None, planned=8)
    assert got["task_completion"] == "4/6"
    assert got["completion_of_all_requested"] == "4/8"
    assert got["model_or_primary_completion"] == "2/6"  # "model" and "tool-error"
    assert got["code_only_success"] == "1/6"
    assert got["rescued_by_fallback"] == "1/6"
    assert got["provider_errors"] == "1/6"
    assert got["turn_errors"] == "1/6"
    assert (got["started_runs"], got["fully_scored_runs"], got["interrupted_runs"], got["skipped_runs"]) == (6, 5, 1, 2)
    assert got["run_status"] == "incomplete"


@pytest.mark.parametrize("broken", [{"say": "Sav", "cut": True}, "garbage"], ids=["cut-stream", "malformed"])
def test_a_reply_that_breaks_after_the_write_is_not_a_model_success(live_env, broken):
    provider = FakeProvider(PREFLIGHT, {"tool": ROTI}, broken)
    summary, (row,) = run_live(live_env, provider, 10, "log-roti")
    assert [x[0] for x in row["actual_state"]] == ["Plain Roti"]  # written once, not replayed
    assert row["provider_error"] and summary["model_or_primary_completion"] == "0/1"
