# Agent evaluation: live mode

Run `20261224T155847Z-live-85e04b`, 2026-12-24T15:58:47+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `f2a2c3e6e5c7`, model `openai/gpt-oss-120b`. Scenarios are **synthetic, agent-authored development cases**.

Live mode calls a real model. Cases answered by the offline fallback are not counted as model successes.

| Metric | Value |
|---|---|
| runs | 1 |
| task completion | 1/1 |
| model or primary completion | 0/1 |
| rescued by fallback | 1/1 |
| exact state match | 1/1 |
| cases with unwanted writes | 0/1 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 0/0 |
| unsupported guesses | 0/0 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 1/1 |
| provider errors | 1/1 |
| tool calls per case | 1 |
| tokens total | 12336.0 |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 1284.2 |
| first visible p95 (ms) | 2136.1 |
| turn p50 (ms) | 1898.3 |
| turn p95 (ms) | 2174.9 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| repeat-meal | idempotency | pass |  | agent:openai/gpt-oss-120b, offline-fallback |

**Warning:** 1 of 1 runs did not get a model answer. Only 'model or primary completion' describes the model; overall completion includes the offline fallback.

Scenario provenance: synthetic (agent-authored).
