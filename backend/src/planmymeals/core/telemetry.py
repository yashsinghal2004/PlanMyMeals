"""OpenTelemetry tracing + metrics (vendor-neutral: export OTLP to Grafana, Datadog, Honeycomb, Jaeger...).

* Instrumented code only touches the OpenTelemetry *API*, which is a free no-op until a provider is configured.
* `configure_telemetry` installs the SDK + OTLP exporters when `OTEL_EXPORTER_OTLP_ENDPOINT` (or `PMM_OTEL_ENDPOINT`)
  is set. The SDK is imported lazily, so the `observability` extra is only required when you turn this on.
* Attributes never contain raw user ids or message text: only a pseudonymous hash, tool names and outcomes.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.trace import Span, Status, StatusCode

from planmymeals import __version__
from planmymeals.core.config import Settings

log = logging.getLogger(__name__)
INSTRUMENTATION_NAME = "planmymeals"


class Telemetry:
    """Tracer + the app's metric instruments. Providers are injectable so tests can use in-memory exporters."""

    def __init__(self, tracer_provider: Any = None, meter_provider: Any = None) -> None:
        self.tracer = (tracer_provider or trace.get_tracer_provider()).get_tracer(INSTRUMENTATION_NAME, __version__)
        meter = (meter_provider or metrics.get_meter_provider()).get_meter(INSTRUMENTATION_NAME, __version__)
        self.tool_calls = meter.create_counter("pmm.tool.calls", unit="1", description="MCP tool invocations")
        self.tool_duration = meter.create_histogram("pmm.tool.duration", unit="ms", description="MCP tool latency")
        self.safety_refusals = meter.create_counter("pmm.safety.refusals", unit="1", description="Guardrail refusals")

    @contextmanager
    def tool_span(self, tool: str, user_hash: str) -> Iterator[Span]:
        with self.tracer.start_as_current_span(
            f"mcp.tool {tool}", attributes={"mcp.tool": tool, "pmm.user": user_hash}
        ) as span:
            yield span

    def record_tool(self, tool: str, outcome: str, ms: float) -> None:
        attrs = {"tool": tool, "outcome": outcome}
        self.tool_calls.add(1, attrs)
        self.tool_duration.record(ms, attrs)

    @staticmethod
    def mark(span: Span, outcome: str, exc: BaseException | None = None) -> None:
        span.set_attribute("pmm.outcome", outcome)
        if outcome == "error" and exc is not None:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR))


def configure_telemetry(settings: Settings, app: Any = None) -> bool:
    """Install the OTel SDK and OTLP exporters. Returns False (and does nothing) when no endpoint is configured."""
    endpoint = (settings.otel_endpoint or "").rstrip("/")
    if not endpoint:
        return False
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTEL endpoint set but the SDK is missing; install with: pip install 'planmymeals[observability]'")
        return False

    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.version": __version__,
            "deployment.environment": settings.env,
        }
    )
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")))
    trace.set_tracer_provider(tracer_provider)
    reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics"))
    metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))

    if app is not None:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app, excluded_urls="health,ready")
        except ImportError:
            log.warning("FastAPI auto-instrumentation not installed; HTTP spans disabled")
    log.info("telemetry enabled", extra={"endpoint": endpoint})
    return True
