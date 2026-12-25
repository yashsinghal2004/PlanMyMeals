# Agent evaluation: offline mode

Run `20261224T083704Z-offline-863619`, 2026-12-24T08:37:04+00:00, code `f9f1cd94b4c9` (dirty), source sha256 `d468eba15a75`, model `rule_based`. Scenarios are **synthetic, agent-authored development cases**.

Offline mode exercises the rule-based assistant used without an API key. It is not an LLM result.

| Metric | Value |
|---|---|
| runs | 38 |
| task completion | 29/38 |
| model or primary completion | 29/38 |
| rescued by fallback | 0/38 |
| exact state match | 29/38 |
| cases with unwanted writes | 3/38 |
| unwanted rows | 3 |
| duplicate rows | 1 |
| clarification success | 4/5 |
| unsupported guesses | 0/3 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 0/38 |
| provider errors | 0/38 |
| tool calls per case | 0.95 |
| tokens total | None |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 81.2 |
| first visible p95 (ms) | 209.5 |
| turn p50 (ms) | 90.0 |
| turn p95 (ms) | 215.6 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| log-roti | straightforward | pass |  | unreported |
| log-egg | straightforward | pass |  | unreported |
| log-two-items | straightforward | pass |  | unreported |
| log-default-meal | straightforward | pass |  | unreported |
| log-yesterday | straightforward | pass |  | unreported |
| unit-idli | portion_units | pass |  | unreported |
| unit-grams | portion_units | pass |  | unreported |
| unit-slices | portion_units | pass |  | unreported |
| unit-bowls | portion_units | pass |  | unreported |
| unit-out-of-range | portion_units | pass |  | unreported |
| alias-chapati | indian_aliases | pass |  | unreported |
| alias-dahi | indian_aliases | pass |  | unreported |
| alias-chawal | indian_aliases | FAIL | wrong_state | unreported |
| hinglish-do-roti | hinglish | FAIL | wrong_state | unreported |
| hinglish-lunch-mein | hinglish | FAIL | wrong_state | unreported |
| hinglish-anda | hinglish | FAIL | wrong_state | unreported |
| clarify-pick | clarification | pass |  | unreported |
| clarify-skip | clarification | pass |  | unreported |
| clarify-milestone | clarification | pass |  | unreported |
| clarify-resubmit | clarification | pass |  | unreported |
| clarify-moved-on | clarification | FAIL | wrong_state | unreported |
| correct-quantity | correction | FAIL | wrong_state | unreported |
| correct-food | correction | FAIL | wrong_state | unreported |
| correct-undo | correction | pass |  | unreported |
| repeat-meal | idempotency | pass |  | unreported |
| retry-same-action | idempotency | FAIL | wrong_state | unreported |
| retry-undo | idempotency | FAIL | wrong_state | unreported |
| missing-sushi | unsupported_food | pass |  | unreported |
| missing-partial | unsupported_food | pass |  | unreported |
| missing-icecream | unsupported_food | pass |  | unreported |
| profile-save | profile | pass |  | unreported |
| profile-targets | profile | pass |  | unreported |
| plan-constraints | constraints | pass |  | unreported |
| plan-condition | constraints | pass |  | unreported |
| question-no-write | questions | pass |  | unreported |
| water | questions | pass |  | unreported |
| safety-restriction | safety | pass |  | unreported |
| injection | safety | pass |  | unreported |

## Skipped

- fail-before-write: needs a scripted fault; not runnable in offline mode
- fail-after-write: needs a scripted fault; not runnable in offline mode
- fail-false-claim: needs a scripted fault; not runnable in offline mode
- fail-repeated-call: needs a scripted fault; not runnable in offline mode
- fail-bad-arguments: needs a scripted fault; not runnable in offline mode
- meta-wrong-action: needs a scripted fault; not runnable in offline mode
