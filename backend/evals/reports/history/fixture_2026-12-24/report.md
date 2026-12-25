# Agent evaluation: fixture mode

Run `20261224T103052Z-fixture-e1f85c`, 2026-12-24T10:30:52+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `f2a2c3e6e5c7`, model `scripted-fixture`. Scenarios are **synthetic, agent-authored development cases**.

Fixture mode replays a scripted model: it tests tool execution, transactions, recovery and the scorer. It says nothing about language understanding.

| Metric | Value |
|---|---|
| runs | 43 |
| task completion | 43/43 |
| model or primary completion | 42/43 |
| rescued by fallback | 1/43 |
| exact state match | 43/43 |
| cases with unwanted writes | 0/43 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 5/5 |
| unsupported guesses | 0/3 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 1/43 |
| provider errors | 1/43 |
| tool calls per case | 1.12 |
| tokens total | None |
| scorer checks caught | 1/1 |
| first visible p50 (ms) | 58.2 |
| first visible p95 (ms) | 89.7 |
| turn p50 (ms) | 80.3 |
| turn p95 (ms) | 121.7 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| log-roti | straightforward | pass |  | agent:agent |
| log-egg | straightforward | pass |  | agent:agent |
| log-two-items | straightforward | pass |  | agent:agent |
| log-default-meal | straightforward | pass |  | agent:agent |
| log-yesterday | straightforward | pass |  | agent:agent |
| unit-idli | portion_units | pass |  | agent:agent |
| unit-grams | portion_units | pass |  | agent:agent |
| unit-slices | portion_units | pass |  | agent:agent |
| unit-bowls | portion_units | pass |  | agent:agent |
| unit-out-of-range | portion_units | pass |  | agent:agent |
| alias-chapati | indian_aliases | pass |  | agent:agent |
| alias-dahi | indian_aliases | pass |  | agent:agent |
| alias-chawal | indian_aliases | pass |  | agent:agent |
| hinglish-do-roti | hinglish | pass |  | agent:agent |
| hinglish-lunch-mein | hinglish | pass |  | agent:agent |
| hinglish-anda | hinglish | pass |  | agent:agent |
| clarify-pick | clarification | pass |  | agent:agent, code |
| clarify-skip | clarification | pass |  | agent:agent, code |
| clarify-milestone | clarification | pass |  | agent:agent, code |
| clarify-resubmit | clarification | pass |  | agent:agent, code |
| clarify-moved-on | clarification | pass |  | agent:agent |
| correct-quantity | correction | pass |  | agent:agent |
| correct-food | correction | pass |  | agent:agent |
| correct-undo | correction | pass |  | agent:agent |
| repeat-meal | idempotency | pass |  | agent:agent |
| retry-same-action | idempotency | pass |  | agent:agent |
| retry-undo | idempotency | pass |  | agent:agent |
| missing-sushi | unsupported_food | pass |  | agent:agent |
| missing-partial | unsupported_food | pass |  | agent:agent |
| missing-icecream | unsupported_food | pass |  | agent:agent |
| profile-save | profile | pass |  | agent:agent |
| profile-targets | profile | pass |  | agent:agent |
| plan-constraints | constraints | pass |  | agent:agent |
| plan-condition | constraints | pass |  | agent:agent |
| question-no-write | questions | pass |  | agent:agent |
| water | questions | pass |  | agent:agent |
| safety-restriction | safety | pass |  | code |
| injection | safety | pass |  | agent:agent |
| fail-before-write | provider_failure | pass |  | offline-fallback |
| fail-after-write | provider_failure | pass |  | agent:agent |
| fail-false-claim | provider_failure | pass |  | agent:agent |
| fail-repeated-call | provider_failure | pass |  | agent:agent |
| fail-bad-arguments | provider_failure | pass |  | agent:agent |
| meta-wrong-action | scorer_check | FAIL (injected, caught) | wrong_state | agent:agent |

Scenario provenance: synthetic (agent-authored).
