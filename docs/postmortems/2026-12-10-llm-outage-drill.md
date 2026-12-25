# Postmortem (game-day drill): LLM provider outage

**Type:** simulated failure, automated as `tests/test_resilience.py::test_fallback_llm_stops_calling_dead_primary_and_exports_metrics`.
No real users were affected; this documents what the drill proves and the gap it exposed.

## Summary
The primary LLM provider was made to fail on every call. With the pre-2.1 `FallbackLLM` every request still got an
answer from the deterministic fallback, but **each request first paid the provider's full timeout plus SDK retries**
(up to `30 s x (1 + 2 retries)` with default settings) before degrading. User-visible: correct but very slow answers
for the whole outage.

## Timeline (drill, 6 sequential requests, breaker threshold 2)
| Request | Behaviour after the fix |
|---|---|
| 1-2 | Provider called, fails, fallback answers; breaker counts 2 consecutive failures → **OPEN** |
| 3-6 | Provider **not called** (`CircuitOpenError`), fallback answers immediately |

Asserted in the test: provider calls = 2 (not 6); `pmm_circuit_state{name="llm"} = 2`;
`pmm_llm_fallbacks_total{reason="circuit_open"} = 4`.

## Root cause
Retry + fallback without a circuit breaker: a dead dependency is retried on every request (retry amplification), and
nothing reported the degradation.

## What went well
Fallback path kept every user answered; safety checks never depend on the LLM.

## Action items
| # | Action | Type | Status |
|---|---|---|---|
| 1 | Circuit breaker around the provider, half-open single-probe recovery (`llm/resilience.py`) | mitigate | done |
| 2 | Export circuit state and fallback counters; alerts `LLMCircuitOpen`, `HighLLMFallbackRate` | detect | done |
| 3 | Retry only transient errors (408/409/429/5xx, timeouts) with full-jitter backoff; embeddings client no longer double-retries | prevent | done |
| 4 | Runbook section "LLM provider down" | mitigate | done |
| 5 | Run a real-provider fault-injection drill in staging each quarter | detect | open |
