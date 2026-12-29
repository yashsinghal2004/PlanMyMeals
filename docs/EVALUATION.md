# Evaluation

There are two separate harnesses: **agent scenarios** (does a conversation leave the right rows in the database?) and
**component benchmarks** (retrieval, extraction, planner, confidence model).

## Agent scenarios

### Kinds of evidence

These are reported separately and should not be combined.

| Kind | What it shows | Status | Results |
|---|---|---|---|
| Scripted model (`fixture`) | Tool execution, transactions, recovery and the scorer. Nothing about language understanding | 43/43 | [`fixture_2026-12-25`](../backend/evals/reports/fixture_2026-12-25) |
| Offline rule-based assistant (`offline`) | The no-key path. Not a language model | 37/38 | [`offline_2026-12-25`](../backend/evals/reports/offline_2026-12-25) |
| Real tool-calling model (`live`) | `openai/gpt-oss-120b` via Groq | 35/38 once; the re-run after fixes failed to measure | [`live_before_fix`](../backend/evals/reports/live_before_fix), [`live_after_fix`](../backend/evals/reports/live_after_fix), [`live_recheck`](../backend/evals/reports/live_recheck) |
| Independently authored scenarios, real users | Generalization | **None collected** | [pilot guide](pilot/GUIDE.md) |

### How the scenarios were created

All scenarios are synthetic development cases written by the coding agent that also changed the code, during the same
work. No independently authored scenario has been evaluated.

- [`dev_v1.jsonl`](../backend/evals/scenarios/dev_v1.jsonl) has 44 cases: 38 that run in every mode, five scripted-fault
  cases and one check that the scorer catches a wrong action (not counted in task scores).
- [`dev_v2_clarify.jsonl`](../backend/evals/scenarios/dev_v2_clarify.jsonl) has nine multi-turn cases, written together
  with the ask-before-saving change.
- Each case records its setup, user turns, expected rows, allowed tools and rubric.

Because the author of the cases also wrote the fixes, and could see which cases failed, the scores measure regressions
rather than generalization. For independent scenarios there is a
[template](../backend/evals/scenarios/independent_template.csv) with author, reviewer and consent fields, imported with
`python -m evals.independent`.

### Run records

Each run directory holds `config.json` (revision, dirty flag, source and scenario hashes, versions, machine),
`cases.jsonl` (raw per-case results), `summary.json`, `report.md`, a bug report per failure and a hash manifest.

[`offline_current`](../backend/evals/reports/offline_current),
[`fixture_current`](../backend/evals/reports/fixture_current) and
[`history/`](../backend/evals/reports/history) hold results from earlier code. Despite their names they are superseded,
and are kept unaltered for comparison.

The scripted-model run is marked `mixed` because its injected faults deliberately trigger the fallback.

### Offline assistant, before and after

The same 38 cases were run before and after the reliability changes.

| | Before | After |
|---|---|---|
| Task completion | 29/38 | 37/38 |
| Cases with unwanted writes | 3/38 | 0/38 |
| Duplicate rows | 1 | 0 |
| Clarification success | 4/5 | 5/5 |

The offline run requests 43 cases. Five need a scripted fault and are skipped, so the report marks the run
`incomplete`; completion of all requested cases is 37/43.

The nine earlier failures were: Hinglish reports (3), verb-less Hindi (1), a clarification abandoned by a new message
(1), chat correction (2) and retried actions (2).

**The remaining failure** is `alias-chawal` ("chawal and daal for dinner"). The message has no verb and "daal" matches
several dals, so the assistant now saves nothing and asks about each item. The one-turn rubric expects an immediate
save; the label was not changed. The multi-turn behaviour is scored separately in
[`dev_v2_clarify.jsonl`](../backend/evals/scenarios/dev_v2_clarify.jsonl) (9/9,
[`offline_clarify_2026-12-25`](../backend/evals/reports/offline_clarify_2026-12-25)). Those scenarios were written with
the change, so they are a regression check only. A tool-calling model still resolves "daal" through the catalogue
alias.

**Limits of this comparison**

- The Hinglish parser and clarification rules were written after seeing those scenarios fail.
- The "before" code is revision `f9f1cd9` plus uncommitted changes, not a commit. Its only copy is `source.tar.gz` in
  [`offline_baseline_f9f1cd9_worktree`](../backend/evals/reports/offline_baseline_f9f1cd9_worktree), saved after the
  run. It matches the `source_sha256` recorded in that run's `config.json`.
- The 38 cases missed "2 rotis but don't log it", which saved the rotis. It was fixed afterwards with a test.

### Scripted-model fix

`unit-slices` saved "2 slice bread" as two servings (four slices) because "slices" and "slice" stemmed differently:
42/43 in [`fixture_before_unit_fix`](../backend/evals/reports/fixture_before_unit_fix), 43/43 in
[`fixture_current`](../backend/evals/reports/fixture_current). Other code changed between those runs, but only this fix
touches the path to that row. A catalogue-wide test added later found a larger case the 43 scenarios had not:
"6 pieces chicken tikka" saved six servings (900 g).

### Real model (one run, 2026-12-24)

| Metric | Value |
|---|---|
| Task completion, model or code, no fallback | 35/38 |
| Provider errors | 0/38 |
| Cases with unwanted writes | 1/38 |
| Duplicate rows, cross-user writes, constraint violations | 0 |
| Clarification success | 4/5 |
| Tokens | 444,792 (no cost figure: no dated price source) |
| Turn latency p50 / p95 | 13.4 s / 37.3 s (cause not investigated) |

One run per case, so variability is unknown. The five scripted-fault cases cannot run against a live model.

| Failure | What happened | Change | Rechecked with the model |
|---|---|---|---|
| `clarify-resubmit` | A second "cancel" made the model undo saved rotis | A bare "cancel", "skip" or "never mind" with nothing open is answered by code | Passed once (model and code) |
| `repeat-meal` | An identical second meal was not logged | Prompt: each new report is a new meal | Passed once, with 75 s between turns |
| `log-default-meal` | A banana was filed as a snack with no meal stated | Prompt: omit `meal_type` unless named | Passed once |

A model could still call a removal tool on some other phrasing.

### Provider failures

- **Full re-run after the fixes: not a model result.** 32 of 38 cases hit provider errors and were answered by the
  offline fallback. Its report shows 37/38, which mostly measures the fallback; do not quote it as a model score. The
  likely cause is a rate or daily token limit, but error types were not recorded.
- **Targeted recheck:** two attempts at `repeat-meal` fell back to the offline assistant. The errors were not captured;
  a per-minute token limit is likely but unconfirmed (one two-turn case used about 21,000 tokens).

See [`NOT_A_MODEL_RESULT.md`](../backend/evals/reports/live_after_fix/NOT_A_MODEL_RESULT.md) and
[`NOTE.md`](../backend/evals/reports/live_recheck/NOTE.md).

### Behaviour before the reliability changes

Recorded by running the earlier code with disposable accounts.

| Request | Earlier behaviour | Now |
|---|---|---|
| "I had two rotis and chicken for lunch." | Asked about chicken with nothing saved | Rotis are saved; only the chicken is asked about |
| Same `POST /meals` twice with one `Idempotency-Key` | Two rows | One row |
| A clear and an unclear item, then an unrelated message | Neither saved | The clear item is saved |
| Unclear item with quantity 500 | 500 servings saved after the answer | The range limit applies |
| Model writes, times out, then is retried | Two rows | One row |
| Model claims to have logged food without a tool call | Claim shown, nothing saved | Claim rejected |
| Delete the account | Typed text left in the checkpoint file | Erased |

### Reproduce

From `backend/`:

```bash
python -m evals.demo                                        # the failure timeline
python -m evals.agent --mode offline --gate                 # offline suite
python -m evals.agent --mode fixture --gate                 # scripted-model suite
python -m evals.agent --mode offline --gate --scenarios evals/scenarios/dev_v2_clarify.jsonl
python -m evals.agent --mode offline --case hinglish-anda   # one case
python -m evals.agent --explain evals/reports/offline_2026-12-25 --case alias-chawal
python -m evals.agent --mode fixture --case meta-wrong-action   # the scorer catches a wrong action
```

`tests/test_claim_trace.py` recomputes the offline before/after figures from `cases.jsonl`, checks the run manifests,
and checks that the recorded source hashes match both the archived baseline and the current
`src/planmymeals`. **Any edit there, including a comment, fails that test until a new run is recorded.**

### Running against a real model

This costs money or needs a local server, and sends the synthetic development scenarios to the endpoint. In
`backend/.env` or the shell (the values below match the earlier run):

```bash
PMM_LLM_PROVIDER=openai
PMM_LLM_BASE_URL=https://api.groq.com/openai/v1
PMM_LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=your-key
```

```bash
python -m evals.agent --mode live --allow-external-model --max-model-calls 200 --min-call-interval 20
```

- **Size:** 38 cases, 52 user turns plus a preflight; a turn usually takes two requests. Check your token limits first.
- **Budget:** `--max-model-calls` is enforced where requests leave (`evals/budget.py`) and counts preflight, tool
  follow-ups, fallback calls, retries and failures. Retries happen only for timeouts, connection errors, 429 and 5xx,
  at most twice, and never re-run a tool that already wrote.
- **Endpoint:** the key is sent only to HTTPS hosts listed in `evals/endpoint.py` or a loopback server. Add hosts with
  `PMM_EVAL_ALLOWED_HOSTS`. Redirects are refused.
- **Reading results:** `run_status` is `complete`, `mixed` (some fallback or provider error) or `incomplete` (budget or
  skipped cases; expected for live runs). Quote `model_or_primary_completion` with `completion_of_all_requested`.
- **Cost** is reported only with `--price-per-mtok` and a dated `--price-source`.
- In GitHub, set the variable `EVAL_LLM_BASE_URL` and the secret `EVAL_LLM_API_KEY`, then run the manual workflow.

Independently authored scenarios need their authors' consent before being sent to any provider.

## Component benchmarks

`python -m evals.run` writes [`results.md`](../backend/evals/results.md), and
[`check_thresholds.py`](../backend/evals/check_thresholds.py) gates CI on it. The figures below are from the saved file
generated 2026-12-10. Use `--out <directory>` to run without overwriting it.

**Food retrieval** (100 labelled queries over 120 foods)

| Retriever | top-1 | recall@3 | MRR |
|---|---|---|---|
| BM25 only | 88.0% | 93.0% | 0.903 |
| Fuzzy only | 97.0% | 97.0% | 0.970 |
| Hybrid (BM25 + fuzzy, RRF) | 99.0% | 100.0% | 0.995 |

Auto-resolve precision was 100% at 95% coverage, 5/5 generic queries asked for clarification, and 6/6 unsupported foods
were not silently logged. The hybrid-over-fuzzy gain is 2 queries in 100, so it is not strong evidence of improvement.
Dense embeddings are tested with a stub but their retrieval quality is not benchmarked.

**Meal planner** (300 synthetic users)

| Metric | Algorithmic planner | Adversarial proposals |
|---|---|---|
| Diet or allergy violations | 0 | 0 |
| Unsafe foods proposed and blocked | n/a | 651 / 651 |
| Calorie error, mean / p95 | 0.96% / 2.7% | 1.04% / 2.2% |
| Plans within 10% of calorie target | 99.7% | 99.0% |

"Adversarial proposals" means a stand-in model proposes random foods from the whole catalogue. Macro balance is weak:
the algorithmic plans have a median +19% protein and -45% fat against target, partly because the sample catalogue is
low in fat.

**Language understanding** (66 cases, rule-based analyzer): 100% on intent, profile fields and meal items. The cases
were written alongside the analyzer, so this is a regression suite, not a generalization benchmark.

**Retrieval-confidence model:** see the [model card](MODEL_CARD.md).

### Earlier defects found by tests and evaluation

| Found by | Defect |
|---|---|
| Unit test | "rotis" and "idlis" were not stemmed |
| Evaluation | Fuzzy matching accepted unrelated foods ("sushi" matched "Sweet Lassi") |
| Evaluation | Planner calorie error was 11% mean, 35% p95; now about 1% and 2.7% |
| Evaluation | The quantity word "a" removed the first letter of "almonds" |
| Smoke test | A placeholder API key enabled the model path |
| Smoke test | A paneer-heavy day reached twice the fat target |
