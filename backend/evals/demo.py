"""One command: watch a turn fail after its write, get retried, and still save exactly once.

    python -m evals.demo

A scripted model stands in for the LLM (it calls the real tool, then "times out"), so this needs no key and no
network. Everything else is the real API over HTTP and a real SQLite file in a temporary directory."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.agent import ScriptedModel, account, send, serve, settings_for
from planmymeals.api.app import create_app

MESSAGE = "I had 2 rotis for lunch"
LOG = {"tool": "log_meal", "args": {"items": [{"name": "roti", "quantity": 2, "meal_type": "lunch"}]}}


def table(db: Path, sql: str) -> list[tuple]:
    con = sqlite3.connect(db)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = Path(tmp) / "eval.db"
        model = ScriptedModel(queue=[])
        with serve(create_app(settings_for("fixture", Path(tmp)), chat_model=model)) as client:
            me = account(client, "demo@example.com")

            def turn(step: str, action_id: str, script: list) -> None:
                model.queue = list(script)
                events = send(client, me, {"message": MESSAGE, "action_id": action_id})["events"]
                reply = " ".join(
                    e.get("content", e.get("message", "")) for e in events if e["type"] in ("token", "replace", "error")
                )
                done = next((e for e in events if e["type"] == "done"), {})
                print(f"\n{step}\n  request      {MESSAGE!r} action_id={action_id[:8]}")
                print(f"  tool actions {[e['tool'] for e in events if e['type'] == 'tool_start']}")
                print(f"  response     {' '.join(reply.split())[:200]!r}")
                print(f"  provider     {done.get('provider')}  replayed={done.get('replayed', False)}")
                print(f"  meal_logs    {table(db, 'select food_name, servings from meal_logs')}")  # noqa: S608
                print(f"  receipts     {table(db, 'select kind, count(*) from write_receipts group by kind')}")  # noqa: S608

            first = uuid.uuid4().hex
            turn("1. The model writes, then times out", first, [LOG, "FAIL"])
            turn("2. The client retries the SAME action", first, [LOG, {"say": "Logged."}])

            second = uuid.uuid4().hex
            headers = {**me, "Idempotency-Key": second}
            body = {"message": "I had a banana"}
            banana = {"tool": "log_meal", "args": {"items": [{"name": "banana", "quantity": 1}]}}
            model.queue = [banana, {"say": "Logged."}]
            with ThreadPoolExecutor(8) as pool:
                codes = sorted(
                    pool.map(lambda _: client.post("/api/v1/chat", json=body, headers=headers).status_code, range(8))
                )
            print(f"\n3. Eight concurrent sends of one action\n  HTTP         {codes} (409 = already in progress)")
            after = table(db, "select food_name, count(*) from meal_logs group by food_name")
            print(f"  rows per food {after}")

        ok = dict(after).get("Plain Roti") == 1 and dict(after).get("Banana") == 1
    print("\nOK: each action was saved exactly once" if ok else "\nFAILED: a duplicate was saved")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
