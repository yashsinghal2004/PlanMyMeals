# Reliability: from a message to a database row

One question drives this page: **can the assistant ask about an unclear item, save the intended meal exactly once, and
let the person correct it, even when the model or the network fails?**

## The path

```mermaid
flowchart LR
    B[Browser<br/>action_id per send] --> P[Next.js proxy] --> A[FastAPI] --> T[ChatTurnService]
    T -->|seen this action_id| R[replay stored outcome, no write]
    T -->|answers an open question| C[code commits the choice]
    T -->|otherwise| M[LangGraph MealAgent<br/>or offline graph]
    M --> S[TrackingService]
    C --> S
    S -->|one transaction| DB[(meal_logs + write_receipts)]
    M --> V[verify reply and 'saved' claims] --> B
```

- **Action id.** The client names each send. The server scopes it to the user, fingerprints the request and stores the
  outcome. The same id with different content is rejected (409). Message text and model tool-call ids are never used to
  detect a retry, so eating the same thing twice is two events.
- **Write receipt.** Each write stores a receipt in the *same transaction* as the row, keyed by user and operation. A
  replayed operation finds the receipt and writes nothing.
- **Detached turn.** A browser that disconnects does not cancel a half-finished turn.
- **Honest fallback.** If the model fails before writing, the offline assistant answers and says so. If it fails after
  writing, the reply lists what was saved and the model is not run again.

**Entry point.** The web app chats through `POST /api/v1/chat/stream` (Next.js proxy, FastAPI, `ChatTurnService`,
then the LangGraph agent or the offline graph). The **Today** page does not use the assistant: it calls
`/api/v1/meals` directly and writes through `TrackingService`. MCP clients enter through the MCP server.

## Behaviour before this work

Recorded by running the pre-change code (`f9f1cd9` plus the then-uncommitted changes) with disposable accounts, before
editing it.

| Request | What happened | Now |
|---|---|---|
| "I had two rotis and chicken for lunch." | asked about chicken with nothing saved; both items saved after the answer | rotis saved at once, the question covers only the chicken |
| the same `POST /meals` twice with one `Idempotency-Key` | two rows | one row |
| a clear item and an unclear one, then an unrelated message | neither saved | the clear item is saved |
| an unclear item with quantity 500 | 500 servings saved after the answer | the range limit still applies |
| model writes, then times out; the retry says the same | two rows | one row |
| model says "I've logged your 2 rotis" with no tool call | claim shown, nothing saved | claim rejected |
| delete the account | typed text left in the checkpoint file | erased |

## Telemetry inventory

| Signal | Existed before | Added |
|---|---|---|
| OpenTelemetry instruments | `pmm.tool.calls`, `pmm.tool.duration`, `pmm.safety.refusals` (MCP) | none |
| OpenTelemetry spans | `mcp.tool <name>`, automatic FastAPI HTTP spans | `pmm.turn`, `pmm.model`, `pmm.verify`, `pmm.db.write` |
| Prometheus | HTTP, model calls/latency/tokens/fallbacks, guardrails, retrieval, drift (uncommitted ops work) | `pmm_turns_total`, `pmm_turn_seconds` (final outcome), `pmm_writes_total` (includes `duplicate_prevented`), `pmm_write_seconds`, `pmm_action_replays_total`, `pmm_timeouts_total`, `pmm_llm_retries_total` |

No label or span attribute carries message text or a user id (`test_logs_and_metrics_never_contain_what_the_user_typed`,
`python -m evals.trace_check`).

## README counts that did not match saved results

The README said the language test had **31** cases from `61694dc` through `f9f1cd9`, while `evals/results.md` at
`68f713d` and `f9f1cd9` already said **66**: the text was not updated when cases were added. Its "352 tests, ~92%
coverage" described `68f713d`/`f9f1cd9`; the README no longer states a count.

## Failure timeline

Reproduce it with `python -m evals.demo` (no key, no network; a scripted model calls the real tool, then "times out").

| Step | Request | Tool action | Transaction | Response | State afterwards |
|---|---|---|---|---|---|
| 1 | "I had 2 rotis for lunch", action `A` | `log_meal` | row and receipt commit; then the model times out | "This was already done, even though the answer didn't finish: saved 2 x Plain Roti" | 1 row, 1 receipt |
| 2 | same message, action `A` (retry) | none | none | the stored outcome, `replayed=true` | 1 row, 1 receipt |
| 3 | 8 concurrent sends of action `B` | one `log_meal` | one commit | 200 for the winner and late replays, 409 while running | 1 more row |

## Recovery

| What you see | What happened | What to do |
|---|---|---|
| "Nothing was saved" with **Retry** | the turn failed before any write | Retry (same action id) |
| "I don't know yet whether this was saved" with **Check and retry** | the connection dropped | press it: you get the stored outcome or the turn runs once |
| "AI unavailable: answered by the offline assistant" | model outage | nothing; check the log. Operators: [RUNBOOK](RUNBOOK.md#llm-provider-down) |
| 409 "already in progress" | the first attempt still holds the action | wait; an abandoned action can be taken over after 120 s |
| "You asked me not to log that" | the message said both to log and not to | send it without that instruction |
| a wrong entry | | change servings or remove it on **Today**, or say "actually it was 3 rotis" / "undo that" |

**Where this does not protect you.** The guarantee is per action id. A REST client that omits `Idempotency-Key`, or an
MCP client that omits `request_id`, gets a fresh id each call, so its own retry *can* duplicate. In the web app, typing
the message again instead of pressing Retry is a new action.

## Evaluation

Four kinds of evidence, never mixed:

| Kind | Status | Where |
|---|---|---|
| Deterministic scripted-model scenarios (tests the plumbing, not language skill) | run | `backend/evals/reports/fixture_2026-12-25` |
| Offline rule-based assistant | run | `backend/evals/reports/offline_2026-12-25` |
| Real tool-calling model (`openai/gpt-oss-120b` via Groq) | full run once: 35/38. Full re-run after fixes **failed to measure**; two cases rechecked | `reports/live_before_fix`, `reports/live_after_fix`, `reports/live_recheck` |
| Independently authored scenarios / real users | **pending: none collected** | [pilot guide](pilot/GUIDE.md) |

All scenarios in the runs above were **written by the coding agent that changed the code** (synthetic, development
set). Every run directory holds `config.json` (revision, dirty flag, source and scenario hashes, versions, machine),
`cases.jsonl` (raw per-case results), `summary.json`, `report.md`, one bug report per failure and a hash manifest.

### Before and after (offline assistant, identical 38 cases)

| | before this work | after |
|---|---|---|
| task completion | 29/38 | 37/38 |
| cases with unwanted writes | 3/38 | 0/38 |
| duplicate rows | 1 | 0 |
| clarification success | 4/5 | 5/5 |

"Before" is the working tree as it stood before this work (revision `f9f1cd9` plus uncommitted changes), in
`reports/offline_baseline_f9f1cd9_worktree`. Error breakdown of its 9 failures: Hinglish reports 3, verb-less Hindi 1,
clarification abandoned by a new message 1, chat correction 2, retried action 2. One still fails: `alias-chawal`
("chawal and daal for dinner"; see [asking before saving](#asking-before-saving)). **The Hinglish parser was written after
seeing those cases fail**, so this is a regression result, not evidence of generalisation.

### Asking before saving

"chawal and daal for dinner" has no verb, and "daal" names one of several dals. The offline assistant now saves nothing,
asks about each item (offering Dal Tadka, Dal Makhani and Moong Dal for "daal"), and writes each pick once. Requests,
questions, negations and lists with an unknown food are not treated as food lists. The original `alias-chawal` label
expects an immediate save and still fails; it was not changed. `evals/scenarios/dev_v2_clarify.jsonl` scores the
multi-turn behaviour (9/9 in `reports/offline_clarify_2026-12-25`). This covers the offline path only: a tool-calling
model still resolves "daal" through the catalogue alias.

### One targeted fix (scripted model, identical 43 cases)

`unit-slices` saved "2 slice bread" as two servings (four slices) because "slices" and "slice" stemmed differently:
42/43 in `reports/fixture_before_unit_fix`, 43/43 in `reports/fixture_current`. Other code changed between those runs,
but only this fix touches the path a scripted case takes to that row. A catalogue-wide test added afterwards found the
larger form of the same fault: "6 pieces chicken tikka" saved six servings (900 g). The 43 cases did not catch it.

### Real model (one run, 2026-12-24)

| | value |
|---|---|
| task completion, model only | 35/38 (no fallbacks, no provider errors) |
| cases with unwanted writes | 1/38 |
| duplicate rows, cross-user writes, constraint violations | 0 |
| clarification success | 4/5 |
| tokens | 444,792 (no cost figure: no dated price source) |
| turn latency p50 / p95 | 13.4 s / 37.3 s (cause not investigated) |

One run per case, so variability is unknown. The 5 scripted-fault cases cannot run against a live model.

| Failure | What happened | Change made | Checked with the model? |
|---|---|---|---|
| `clarify-resubmit` | a second "cancel" made the model call undo and delete saved rotis | a bare "cancel"/"skip" with nothing open is answered by code (deterministic regression test) | the case passed once on the recheck (model and code) |
| `repeat-meal` | an identical second meal was not logged | prompt: each new report is a new meal | passed once, with 75 s between turns |
| `log-default-meal` | banana filed as snack with no meal stated | prompt: omit meal_type unless named | passed once on the rerun |

The recheck (`reports/live_recheck`) also had two attempts where `repeat-meal` fell back to the offline assistant; the
errors were not captured. A per-minute token limit is likely but unconfirmed: one two-turn case used about 21,000 tokens.

The guard covers "cancel", "skip" and "never mind". A model can still call a removal tool on some other phrasing.

### Commands

```bash
cd backend
python -m evals.demo                                        # the failure timeline
python -m evals.agent --mode offline --case hinglish-anda   # one named case
python -m evals.agent --mode offline --gate                 # offline suite
python -m evals.agent --mode fixture --gate                 # scripted-model suite
python -m evals.agent --explain evals/reports/offline_2026-12-25 --case alias-chawal   # replayable bug report
python -m evals.agent --mode fixture --case meta-wrong-action   # the scorer catches a parse-ok, action-wrong case
python -m evals.run --out /tmp/bench                        # retrieval/extraction/planner, published files untouched
```

### Real model (optional, costs money or needs a local server)

Not run for this change. It needs explicit approval of the endpoint, the data (the synthetic development set only) and
the maximum number of requests. To match the earlier run, use the same provider and model, the whole fixed set and a
new run directory (the default). In `backend/.env` or the shell:

```
PMM_LLM_PROVIDER=openai
PMM_LLM_BASE_URL=https://api.groq.com/openai/v1
PMM_LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=<your key>
```

```bash
cd backend
python -m evals.agent --mode live --allow-external-model --max-model-calls 200 --min-call-interval 20
```

- **Size.** 38 cases, 52 user turns plus one preflight; a turn usually takes two requests. The earlier run used 444,792
  tokens, so check your account's per-minute and daily token limits first and raise the interval if needed.
- **Limit.** `--max-model-calls` is exact: it is enforced where requests leave (`evals/budget.py`) and counts preflight,
  tool follow-ups, the offline fallback's own calls, retries and failures. Retries happen only for timeouts,
  connection errors, 429 and 5xx, at most twice, and never re-run a tool that already wrote.
- **Endpoint.** The key is only sent to HTTPS hosts in `evals/endpoint.py` (or a loopback server). Add your own with
  `PMM_EVAL_ALLOWED_HOSTS`. Redirects are refused.
- **Reading the result.** `run_status` is `complete`, `mixed` (some fallback or provider error) or `incomplete`
  (budget or skipped cases; the five scripted-fault cases are always skipped live, so expect `incomplete`). Quote
  `model_or_primary_completion` together with `completion_of_all_requested`.
- **Cost** is reported only with `--price-per-mtok` and a dated `--price-source`. Partial failures stay in the output.
- In GitHub, set the variable `EVAL_LLM_BASE_URL` and the secret `EVAL_LLM_API_KEY`, then run the manual workflow.

**Independent scenarios** need separate consent from their authors before they are sent to any provider.

## Reviewer checklist (about 5 minutes, after `pip install -e ".[dev]"`)

1. `python -m evals.demo` ends with "each action was saved exactly once".
2. Read `tests/test_reliability.py::test_concurrent_duplicates_write_once`, the retry test.
3. `python -m evals.agent --mode offline --gate` reproduces the task score and names the one known failure.
4. `python -m evals.trace_check` shows turn, model, database write and verification in one trace, without user text.
5. Open `evals/reports/offline_2026-12-25/config.json` and compare its hashes with yours.
6. Not verified: the whole suite against a model on the latest prompt, any real user, any verified nutrition data, more than one API replica.

## Short demo script (web app, fictitious data)

1. Register `demo@example.com`. Open Chat. Note the line under each answer naming who answered.
2. Send "I had two rotis and chicken for lunch." Rotis are saved; the question offers buttons.
3. Pick **Grilled Chicken Breast**. Open **Today**: two entries, matching the chat.
4. Say "actually it was 3 rotis". The row changes in place.
5. Stop the API, send "I had dal", restart it, press **Check and retry**: one dal.
6. To show an outage, start the API with `PMM_LLM_PROVIDER=openai`, a dummy `LLM_API_KEY` and
   `PMM_LLM_BASE_URL=http://127.0.0.1:9/v1`: answers are labelled as offline fallback.

## Windows PowerShell and Linux

| | Linux/macOS | Windows PowerShell |
|---|---|---|
| activate | `source venv/bin/activate` | `venv\Scripts\Activate.ps1` |
| environment variable | `export PMM_X=1` | `$env:PMM_X = "1"` |
| chain commands | `a && b` | `a; if ($?) { b }` |
| temporary output | `/tmp/bench` | `$env:TEMP\bench` |
| make targets | `make check` | no `make` by default: run the commands in `backend/Makefile` |

## Engineering decision record

**Where does replay protection live?**

| Option | Why not / why |
|---|---|
| Hash the message text | two identical lunches are real; it would silently drop one |
| Use the model's tool-call id | a retried turn gets new ids, so it protects nothing |
| In-memory lock | lost on restart, and the retry after a crash is the case that matters |
| **Client action id + receipt in the write transaction** (chosen) | survives restarts and lost responses; costs two tables and a client change |

Measured: the retried-action scenarios fail before and pass after; concurrent sends leave one row.
**Revisit** when running more than one API replica (two app instances sharing one PostgreSQL 16 database passed `tests/test_database_concurrency.py` on 2026-12-25; separate machines and load are untested) or when action
and receipt tables grow large enough to need expiry.

**Reproduce this one yourself:** delete the receipt lookup in `TrackingService._write`, run
`pytest tests/test_reliability.py`, and see which tests fail and why.

## Catalogue

`backend/src/planmymeals/data/foods.csv` is **unverified sample data** (`catalog_manifest.json`). An empty allergen list
means none is listed, not that the food is free of it. `python -m planmymeals.data.importer` merges a licensed table
into a new file with source, licence and allergen status; blank allergens become "unknown" and are withheld from anyone
with an allergy. Portion sizes are typical values and have not been checked against a food composition table.

## Found by review, then fixed

| Counterexample | Effect | Regression test (`tests/test_reliability.py`) |
|---|---|---|
| turn timeout while a write is committing | row saved but not recorded, so the fallback could run the message again | `test_a_timeout_during_commit_is_still_known_as_saved` |
| "I haven't had roti today", "maine roti nahi khayi" | a food the person did **not** eat was logged (the Hinglish form was introduced by this work) | `test_negated_and_question_forms_do_not_write` |
| "6 pieces chicken tikka" | saved as six servings (900 g) | `test_every_food_maps_its_own_serving_size_to_one_serving` |
| "I had 2 rotis for lunch but don't log it" (also "do not save") | the rotis were saved anyway | `test_conflicting_instructions_write_nothing_even_if_the_model_tries` |

Negation handling is a word list in the offline parser, not language understanding; other phrasings may still slip through.
