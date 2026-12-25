# Agent evaluation: offline mode

Run `20261225T105701Z-offline-c1d3b6`, 2026-12-25T10:57:01+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `9cdd04936e0a`, model `rule_based`. Scenarios are **synthetic, agent-authored development cases**.

Offline mode exercises the rule-based assistant used without an API key. It is not an LLM result.

| Metric | Value |
|---|---|
| runs | 38 |
| task completion | 37/38 |
| model or primary completion | 37/38 |
| rescued by fallback | 0/38 |
| exact state match | 37/38 |
| cases with unwanted writes | 0/38 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 5/5 |
| unsupported guesses | 0/3 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 0/38 |
| provider errors | 0/38 |
| tool calls per case | 1.11 |
| tokens total | None |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 77.6 |
| first visible p95 (ms) | 125.6 |
| turn p50 (ms) | 93.6 |
| turn p95 (ms) | 140.9 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| log-roti | straightforward | pass |  | offline |
| log-egg | straightforward | pass |  | offline |
| log-two-items | straightforward | pass |  | offline |
| log-default-meal | straightforward | pass |  | offline |
| log-yesterday | straightforward | pass |  | offline |
| unit-idli | portion_units | pass |  | offline |
| unit-grams | portion_units | pass |  | offline |
| unit-slices | portion_units | pass |  | offline |
| unit-bowls | portion_units | pass |  | offline |
| unit-out-of-range | portion_units | pass |  | offline |
| alias-chapati | indian_aliases | pass |  | offline |
| alias-dahi | indian_aliases | pass |  | offline |
| alias-chawal | indian_aliases | FAIL | wrong_state | offline |
| hinglish-do-roti | hinglish | pass |  | offline |
| hinglish-lunch-mein | hinglish | pass |  | offline |
| hinglish-anda | hinglish | pass |  | offline |
| clarify-pick | clarification | pass |  | code, offline |
| clarify-skip | clarification | pass |  | code, offline |
| clarify-milestone | clarification | pass |  | code, offline |
| clarify-resubmit | clarification | pass |  | code, offline |
| clarify-moved-on | clarification | pass |  | offline |
| correct-quantity | correction | pass |  | offline |
| correct-food | correction | pass |  | offline |
| correct-undo | correction | pass |  | offline |
| repeat-meal | idempotency | pass |  | offline |
| retry-same-action | idempotency | pass |  | offline |
| retry-undo | idempotency | pass |  | offline |
| missing-sushi | unsupported_food | pass |  | offline |
| missing-partial | unsupported_food | pass |  | offline |
| missing-icecream | unsupported_food | pass |  | offline |
| profile-save | profile | pass |  | offline |
| profile-targets | profile | pass |  | offline |
| plan-constraints | constraints | pass |  | offline |
| plan-condition | constraints | pass |  | offline |
| question-no-write | questions | pass |  | offline |
| water | questions | pass |  | offline |
| safety-restriction | safety | pass |  | offline |
| injection | safety | pass |  | offline |

## Skipped

- fail-before-write: needs a scripted fault; not runnable in offline mode
- fail-after-write: needs a scripted fault; not runnable in offline mode
- fail-false-claim: needs a scripted fault; not runnable in offline mode
- fail-repeated-call: needs a scripted fault; not runnable in offline mode
- fail-bad-arguments: needs a scripted fault; not runnable in offline mode
- meta-wrong-action: needs a scripted fault; not runnable in offline mode

Scenario provenance: synthetic (agent-authored).
