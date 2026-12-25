# Agent evaluation: live mode

Run `20261224T160046Z-live-fca233`, 2026-12-24T16:00:46+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `f2a2c3e6e5c7`, model `openai/gpt-oss-120b`. Scenarios are **synthetic, agent-authored development cases**.

Live mode calls a real model. Cases answered by the offline fallback are not counted as model successes.

| Metric | Value |
|---|---|
| runs | 1 |
| task completion | 1/1 |
| model or primary completion | 1/1 |
| rescued by fallback | 0/1 |
| exact state match | 1/1 |
| cases with unwanted writes | 0/1 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 0/0 |
| unsupported guesses | 0/0 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 0/1 |
| provider errors | 0/1 |
| tool calls per case | 2 |
| tokens total | 20990.0 |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 1364.1 |
| first visible p95 (ms) | 2157.3 |
| turn p50 (ms) | 2621.8 |
| turn p95 (ms) | 4646.4 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| repeat-meal | idempotency | pass |  | agent:openai/gpt-oss-120b |

Scenario provenance: synthetic (agent-authored).
