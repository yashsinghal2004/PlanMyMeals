"""Validate a real local trace of one agent turn: the spans exist, are linked, and carry no user text.

    python -m evals.trace_check            # prints the span tree; exit 1 if a check fails

Uses the OpenTelemetry SDK with an in-memory exporter and the scripted model. No network, no collector."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from evals.agent import ScriptedModel, account, settings_for
from planmymeals.api.app import create_app

SENTINEL = "SENTINELTRACE"


def main() -> int:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    script = [{"tool": "log_meal", "args": {"items": [{"name": "roti", "quantity": 2}]}}, {"say": SENTINEL}]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        app = create_app(settings_for("fixture", Path(tmp)), chat_model=ScriptedModel(queue=script))
        with TestClient(app) as client:
            headers = account(client, "trace@example.com")
            client.post("/api/v1/chat/stream", json={"message": f"{SENTINEL} 2 rotis"}, headers=headers)
    spans = exporter.get_finished_spans()
    ids = {s.context.span_id: s for s in spans}
    ours = [s for s in spans if s.name.startswith("pmm.")]
    for s in sorted(ours, key=lambda s: s.start_time):
        parent = ids.get(s.parent.span_id).name if s.parent and s.parent.span_id in ids else "-"
        print(f"{s.name:<14} parent={parent:<10} {(s.end_time - s.start_time) / 1e6:8.1f} ms  {dict(s.attributes)}")
    turn = next((s for s in ours if s.name == "pmm.turn"), None)
    problems = [n for n in ("pmm.turn", "pmm.model", "pmm.db.write", "pmm.verify") if n not in {s.name for s in ours}]
    if turn and any(s.context.trace_id != turn.context.trace_id for s in ours):
        problems.append("spans are not in one trace")
    blob = " ".join(str(dict(s.attributes)) + str(s.events) for s in spans)
    problems += [x for x in (SENTINEL, "trace@example.com", "roti") if x.lower() in blob.lower()]
    print("FAILED: " + ", ".join(problems) if problems else "OK: one trace, four stages, no user text")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
