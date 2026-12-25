"""Prometheus metrics: system health *and* model-quality signals, one registry per application instance.

System:   request rate / errors / latency (RED), LLM latency, tokens, circuit-breaker state.
Quality:  LLM fallback rate, guardrail triggers, retrieval confidence and outcome mix, drift scores (PSI).
No label ever contains user ids or message text (cardinality and privacy).
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.http_requests = Counter(
            "pmm_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=r
        )
        self.http_latency = Histogram(
            "pmm_http_request_duration_seconds",
            "HTTP latency",
            ["method", "route"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.llm_calls = Counter("pmm_llm_calls_total", "LLM calls by outcome", ["op", "outcome"], registry=r)
        self.llm_retries = Counter(
            "pmm_llm_retries_total", "Model API requests that were retries", ["client"], registry=r
        )
        self.llm_latency = Histogram(
            "pmm_llm_latency_seconds", "LLM call latency", ["op"], buckets=_LATENCY_BUCKETS, registry=r
        )
        self.llm_tokens = Counter("pmm_llm_tokens_total", "LLM tokens", ["op", "kind"], registry=r)
        self.llm_fallbacks = Counter(
            "pmm_llm_fallbacks_total", "Requests served by the deterministic fallback", ["op", "reason"], registry=r
        )
        self.circuit_state = Gauge("pmm_circuit_state", "0=closed 1=half-open 2=open", ["name"], registry=r)
        self.guardrail_events = Counter(
            "pmm_guardrail_events_total", "Safety / grounding guardrail triggers", ["kind"], registry=r
        )
        self.retrieval_outcomes = Counter(
            "pmm_retrieval_outcomes_total", "Food lookups by outcome", ["status"], registry=r
        )
        self.retrieval_confidence = Histogram(
            "pmm_retrieval_confidence",
            "Calibrated P(top hit is correct)",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
            registry=r,
        )
        self.turns = Counter(
            "pmm_turns_total", "Chat turns by provider and outcome", ["provider", "outcome"], registry=r
        )
        self.turn_latency = Histogram(
            "pmm_turn_seconds", "Chat turn latency", ["provider"], buckets=_LATENCY_BUCKETS, registry=r
        )
        self.writes = Counter("pmm_writes_total", "Food-log writes by outcome", ["kind", "outcome"], registry=r)
        self.write_latency = Histogram(
            "pmm_write_seconds", "Database write latency", ["kind"], buckets=_LATENCY_BUCKETS, registry=r
        )
        self.replays = Counter("pmm_action_replays_total", "Retried actions by handling", ["result"], registry=r)
        self.timeouts = Counter("pmm_timeouts_total", "Model timeouts", ["op"], registry=r)
        self.tool_calls = Counter("pmm_agent_tool_calls_total", "Agent tool calls", ["tool", "outcome"], registry=r)
        self.intents = Counter("pmm_intent_total", "Classified user intents", ["intent"], registry=r)
        self.drift_psi = Gauge(
            "pmm_drift_psi", "Population Stability Index vs training baseline", ["signal"], registry=r
        )
        self.drift_alert = Gauge(
            "pmm_drift_alert", "1 when drift exceeds the retrain threshold", ["signal"], registry=r
        )
        self.model_info = Gauge("pmm_model_info", "Active model artefact versions", ["model", "version"], registry=r)

    def render(self) -> bytes:
        return generate_latest(self.registry)


class NullMetrics(Metrics):
    """Used where no registry is wired (unit tests, scripts): same API, throwaway registry."""
