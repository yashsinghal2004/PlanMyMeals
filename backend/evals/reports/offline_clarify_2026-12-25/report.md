# Agent evaluation: offline mode

Run `20261225T155915Z-offline-631c50`, 2026-12-25T15:59:15+00:00, code `953527465211` (dirty), source sha256 `3518bfac07c1`, model `rule_based`. Scenarios are **synthetic, agent-authored development cases**.

Offline mode exercises the rule-based assistant used without an API key. It is not an LLM result.

| Metric | Value |
|---|---|
| run status | complete |
| requested runs | 9 |
| started runs | 9 |
| fully scored runs | 9 |
| interrupted runs | 0 |
| skipped runs | 0 |
| runs | 9 |
| task completion | 9/9 |
| completion of all requested | 9/9 |
| model or primary completion | 9/9 |
| code only success | 0/9 |
| turn errors | 0/9 |
| rescued by fallback | 0/9 |
| exact state match | 9/9 |
| cases with unwanted writes | 0/9 |
| unwanted rows | 0 |
| duplicate rows | 0 |
| clarification success | 5/5 |
| unsupported guesses | 0/0 |
| constraint violations | 0 |
| cross user violations | 0 |
| fallback frequency | 0/9 |
| provider errors | 0/9 |
| tool calls per case | 1 |
| tokens total | None |
| scorer checks caught | 0/0 |
| first visible p50 (ms) | 84.9 |
| first visible p95 (ms) | 147.5 |
| turn p50 (ms) | 100.6 |
| turn p95 (ms) | 165.0 |

## Per case

| Case | Category | Result | Failure | Provider |
|---|---|---|---|---|
| alias-chawal-v2 | indian_aliases | pass |  | code, offline |
| one-dish-confirmed-v2 | indian_aliases | pass |  | code, offline |
| explicit-dish-and-amount | indian_aliases | pass |  | offline |
| ambiguous-hinglish | clarification | pass |  | offline |
| negated-list | indian_aliases | pass |  | offline |
| question-list | indian_aliases | pass |  | offline |
| declined-list | indian_aliases | pass |  | code, offline |
| list-then-correction | correction | pass |  | code, offline |
| duplicate-send | retry | pass |  | offline |

Scenario provenance: synthetic (agent-authored).
