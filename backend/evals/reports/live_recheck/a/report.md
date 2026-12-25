# Agent evaluation: live mode

Run `20261224T155630Z-live-aa4896`, 2026-12-24T15:56:30+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `f2a2c3e6e5c7`, model `openai/gpt-oss-120b`. Scenarios are **synthetic, agent-authored development cases**.

Live mode calls a real model. Cases answered by the offline fallback are not counted as model successes.

| Metric | Value |
|---|---|
| runs | 2 |
| task completion | 2/2 |
| model or primary completion | 1/2 |
| rescued by fallback | 1/2 |
| exact state match | 2/2 |
| cases with unwanted writes | 0/2 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 1/1 |
| unsupported guesses | 0/0 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 1/2 |
| provider errors | 1/2 |
| tool calls per case | 1.5 |
| tokens total | 12767.0 |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 394.7 |
| first visible p95 (ms) | 2110.2 |
| turn p50 (ms) | 410.4 |
| turn p95 (ms) | 2126.9 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| clarify-resubmit | clarification | pass |  | agent:openai/gpt-oss-120b, code |
| repeat-meal | idempotency | pass |  | offline-fallback |

**Warning:** 1 of 2 runs did not get a model answer. Only 'model or primary completion' describes the model; overall completion includes the offline fallback.

Scenario provenance: synthetic (agent-authored).
