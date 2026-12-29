# Reliability: from a message to a database row

The goal: ask about an unclear item, save the intended meal exactly once, and let the person correct it, even when the
model or the network fails.

## The path

```mermaid
flowchart LR
    B[Browser<br/>action id per send] --> P[Next.js proxy] --> A[FastAPI] --> T[ChatTurnService]
    T -->|action id already seen| R[Replay stored outcome, no write]
    T -->|answers an open question| C[Code commits the choice]
    T -->|otherwise| M[Tool-calling agent<br/>or rule-based assistant]
    M --> S[TrackingService]
    C --> S
    S -->|one transaction| DB[(meal_logs + write_receipts)]
```

Model replies are verified, including claims that something was saved, before they reach the browser.

- **Action id.** The client names each send. The server scopes it to the user, fingerprints the request and stores the
  outcome. Reusing an id with different content is rejected (409). Message text and model tool-call ids are never used
  to detect a retry, so eating the same thing twice is two events.
- **Write receipt.** Each write stores a receipt in the same transaction as the row, keyed by user and operation. A
  replayed operation finds the receipt and writes nothing.
- **Detached turn.** A browser disconnect does not cancel a half-finished turn.
- **Fallback.** If the model fails before writing, the rule-based assistant answers and says so. If it fails after
  writing, the reply lists what was saved and the model is not run again.
- **Clarifications** are rows in `clarifications` and are answered by code for both assistants.

The Today page does not use the assistant: it calls `/api/v1/meals` and writes through `TrackingService`. MCP clients
enter through the MCP server.

## Failure timeline

Reproduce with `python -m evals.demo`: no key or network; a scripted model calls the real tool, then "times out".

| Step | Request | Transaction | Response | State afterwards |
|---|---|---|---|---|
| 1 | "I had 2 rotis for lunch", action `A` | Row and receipt commit, then the model times out | "This was already done, even though the answer didn't finish: saved 2 x Plain Roti" | 1 row, 1 receipt |
| 2 | Same message, action `A` (retry) | None | Stored outcome, `replayed=true` | 1 row, 1 receipt |
| 3 | 8 concurrent sends of action `B` | One commit | 200 for the winner and late replays, 409 while running | 1 more row |

## Recovery

| What you see | What happened | What to do |
|---|---|---|
| "Nothing was saved" with **Retry** | The turn failed before any write | Retry (same action id) |
| "I don't know yet whether this was saved" with **Check and retry** | The connection dropped | Press it: you get the stored outcome, or the turn runs once |
| "AI unavailable: answered by the offline assistant" | Model outage | Nothing. Operators: [runbook](RUNBOOK.md#llm-provider-down) |
| 409 "already in progress" | The first attempt still holds the action | Wait; an abandoned action can be taken over after 120 s |
| "You asked me not to log that" | The message said both to log and not to | Send it without that instruction |
| A wrong entry | | Edit it on **Today**, or say "actually it was 3 rotis" or "undo that" |

## Limits

- The guarantee is per action id. A REST client that omits `Idempotency-Key`, or an MCP client that omits `request_id`,
  gets a new id on each call, so its retry can duplicate. In the web app, retyping a message instead of pressing Retry
  is a new action.
- Negation handling in the rule-based parser is a word list, not language understanding.
- Concurrency was tested with two app instances sharing one PostgreSQL 16 database on 2026-12-25
  (`tests/test_database_concurrency.py`). Separate machines and load are untested.
- Action and receipt tables have no expiry.

## Design decision: where replay protection lives

| Option | Assessment |
|---|---|
| Hash the message text | Two identical lunches are real; one would be silently dropped |
| Use the model's tool-call id | A retried turn gets new ids, so it protects nothing |
| In-memory lock | Lost on restart, and the retry after a crash is the case that matters |
| **Client action id plus a receipt in the write transaction** (chosen) | Survives restarts and lost responses; costs two tables and a client change |

## Regression cases

Found in review and covered in `tests/test_reliability.py`.

| Case | Effect before the fix | Test |
|---|---|---|
| Turn timeout while a write is committing | Row saved but not recorded, so the fallback could run the message again | `test_a_timeout_during_commit_is_still_known_as_saved` |
| "I haven't had roti today", "maine roti nahi khayi" | Food the person did not eat was logged | `test_negated_and_question_forms_do_not_write` |
| "6 pieces chicken tikka" | Saved as six servings (900 g) | `test_every_food_maps_its_own_serving_size_to_one_serving` |
| "I had 2 rotis for lunch but don't log it" | The rotis were saved | `test_conflicting_instructions_write_nothing_even_if_the_model_tries` |

Catalogue limits are covered in the [catalogue audit](CATALOG_AUDIT.md) and results in [evaluation](EVALUATION.md).
