# ML operations

The repository trains one small model, the [retrieval-confidence scorer](MODEL_CARD.md). The chat model and the optional
embedder are third-party.

## Model calls

- **Retries** (`llm/resilience.py`): exponential backoff with full jitter for timeouts, connection errors, 408, 409, 429
  and 5xx only. The chat model uses the SDK's retry; the embeddings client disables SDK retries so they do not multiply.
- **Circuit breaker:** opens after consecutive failures and allows one probe after a cool-down. While open, the provider
  is not called. State is exported as `pmm_circuit_state`.
- **Degradation:** model to rule-based analyzer and algorithmic planner; dense to lexical retrieval; the Redis rate
  limiter fails open.
- **Batching:** concurrent query embeddings can be coalesced (`PMM_EMBEDDING_BATCH_WINDOW_MS`, off by default because a
  lone request would only pay the wait).

## Retrieval performance and caching

Dense retrieval is one NumPy matrix product over normalized vectors. Local embeddings run on ONNX Runtime on CPU.

`python -m evals.bench_retrieval` with a stub embedder and a fixed 8 ms model call (Windows development machine,
111 queries over 120 foods): hybrid plus dense p50 was 15.6 ms cold and 2.4 ms warm; lexical plus fuzzy p50 was about
2.5 ms. These are not real ONNX timings; use `--embedder local` for those.

Query embeddings are cached (bounded LRU) and catalogue indexes are built at startup. Model replies, safety checks, plan
verification and per-user totals are deliberately not cached, because a stale or cross-user result would be a
correctness or privacy bug.

## Drift

`monitoring/drift.py` compares recent scalar events with a baseline: PSI of retrieval match scores, resolve outcomes and
intents, and embedding centroid shift when a dense baseline exists. PSI below 0.1 is stable, 0.1 to 0.25 is watched and
above 0.25 alerts. With fewer than `PMM_DRIFT_MIN_EVENTS` events the result is `insufficient_data`.

Only scalars are stored (`monitor_events`), best-effort, so monitoring cannot fail a request. The initial baseline comes
from the hand-written evaluation set; re-baseline with `python -m planmymeals.monitoring.cli snapshot-baseline` once
real traffic exists.

## Retraining

`python -m planmymeals.mlops.retrain` is deterministic: seeded, content-hashed inputs, query-grouped cross-validation,
absolute quality gates, no regression against the promoted model, and explicit promotion. Runs are recorded in
`models/runs.jsonl` (optionally MLflow). CI fails if the shipped model is stale for the data in the commit, and a weekly
workflow opens a PR when the model changes.

`data/contract.py` validates `foods.csv` (columns, id format, physical bounds, diet and allergen consistency, alias
collisions).

## Model selection

`mlops/challenger.py` compares a small PyTorch MLP (6-8-1) with logistic regression on the same folds (install with
`pip install -e ".[ml]"`; torch is never imported when serving). The challenger must gain at least 0.02 ROC-AUC without
worse calibration.

On 278 candidates from 100 queries: logistic regression ROC-AUC **0.9989**, MLP **0.9984**. The MLP was better
calibrated (ECE 0.009 against 0.020) but did not meet the threshold, so logistic regression is used.

## Not used

At this size (120 foods, a six-feature scorer) the project uses no vector database, feature store, workflow
orchestrator, model quantization or fine-tuning.
