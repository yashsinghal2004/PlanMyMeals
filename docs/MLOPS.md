# ML engineering practices in this repo

What is implemented, where, and the reasoning. Anything not listed here is not implemented (see "Deliberately not done").

## 1. Serving
| Concern | Implementation |
|---|---|
| API | FastAPI, versioned `/api/v1`, pydantic contracts, OpenAPI, SSE streaming; MCP server for agent clients. Probes: `/health` (liveness), `/ready` (DB), `/metrics`. |
| Timeouts | LLM `PMM_LLM_TIMEOUT_S`; Redis 1 s socket timeouts. |
| Retries | `llm/resilience.py::retry_async`: exponential backoff, **full jitter**, only for transient errors (timeout, connection, 408/409/429, 5xx). 4xx is never retried. Chat model uses the SDK's retry (same policy, honours `Retry-After`); the embeddings client uses `retry_async` with SDK retries off so retries never multiply. |
| Circuit breaker | `CircuitBreaker` (closed → open after N consecutive failures → half-open single probe → closed). Wrapped around the LLM in `FallbackLLM`; while open the provider is not called at all. State exported as `pmm_circuit_state`. |
| Graceful degradation | Primary LLM → deterministic rule-based analyzer / algorithmic planner; dense retrieval → lexical; Redis limiter fails open. |
| Batching | Hosted embeddings are sent in batches of 96 (`OpenAIEmbedder.BATCH`); the local embedder encodes the catalogue as one batch. Concurrent *query* embeddings can be coalesced into one model call by `llm/batching.py::MicroBatcher` (`PMM_EMBEDDING_BATCH_WINDOW_MS`, **off by default**: a lone request would only pay the wait; turn it on when concurrent cache-miss lookups are common, and note the first request in a window waits up to the window). Failures reach every waiter, a cancelled caller does not poison its batch, duplicates in a window are embedded once. |
| Rate limiting | Redis fixed-window limiter shared across replicas for REST and MCP (`core/ratelimit.py`); in-memory sliding window if no Redis. |

## 2. Inference efficiency
* Dense retrieval is a single NumPy matrix product over pre-normalised unit vectors (was a Python loop).
* Local embeddings run on **ONNX Runtime** (fastembed, CPU) with an XS (22M-parameter) model; no GPU needed.
* Query-embedding LRU cache (`PMM_EMBEDDING_CACHE_SIZE`). `python -m evals.bench_retrieval` (stub embedder with a
  fixed 8 ms model call, Windows dev machine, 111 queries / 120 foods): hybrid+dense p50 15.6 ms cold → 2.4 ms warm;
  lexical+fuzzy p50 ≈ 2.5 ms. Re-run with `--embedder local` for real ONNX numbers. No quantisation/distillation was
  performed by this repo: the only neural model it serves is a third-party, already-small (22M) ONNX embedder, and the
  scorer is a 6-weight logistic regression, where quantisation would save nothing measurable.

## 3. Caching: what is cached and what is deliberately not
| Cached | Why safe |
|---|---|
| Query embeddings (bounded LRU) | Pure function of (model, text); no user data beyond a short food phrase; bounded memory |
| Catalogue vectors, BM25 index | Built once at startup from an immutable file |

| **Not** cached | Why |
|---|---|
| LLM analyses / replies | Depend on conversation state, profile and *safety rules*; a stale or cross-user hit is a correctness and privacy bug |
| Safety gate, plan verification | Must run on every request against current profile data |
| Per-user nutrition totals | Change with every log; invalidation cost > recompute cost (indexed SQL query) |

## 4. Monitoring (system and model quality)
Prometheus at `/metrics` (optionally token-protected), OpenTelemetry traces/metrics over OTLP, JSON logs with request IDs.
Quality signals, not just RED metrics: LLM fallback rate and reason, circuit state, guardrail triggers
(`unverified_figures`, safety categories), retrieval outcome mix and calibrated confidence histogram, intent mix, drift PSI.
No label or log field carries user ids or message text. Alert rules: `deploy/monitoring/alerts.yaml`.

## 5. Drift detection and retraining
* **Signals** (`monitoring/drift.py`, pure NumPy): *data drift* = PSI of retrieval match scores; *prediction/label drift* =
  categorical PSI of resolve outcomes and classified intents; *embedding drift* = centroid cosine shift (`centroid_shift`,
  for when a dense baseline is captured). Thresholds: PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 alert. Fewer than
  `PMM_DRIFT_MIN_EVENTS` events ⇒ `insufficient_data`, never a guess.
* **Storage:** scalar events only, table `monitor_events` (buffered, best-effort, never breaks a request); window and
  retention are configurable. Evaluated every `PMM_DRIFT_INTERVAL_S` and exported as `pmm_drift_psi`/`pmm_drift_alert`.
* **Baseline:** written by the training job from the validated eval set; `monitoring.cli snapshot-baseline` re-baselines from
  production once real traffic exists (the eval set is hand-written, so expect an initial alert until you do).
* **Retraining:** `python -m planmymeals.mlops.retrain`: deterministic (seed, content-hashed data, closed-form-ish Newton
  solver), grouped k-fold evaluation, absolute gates + no-regression vs the promoted model, versioned registry with
  lineage (git revision, data hash, params, metrics), explicit promotion. Scheduled weekly by
  `.github/workflows/retrain.yml`, which opens a PR rather than deploying. CI also fails if the shipped model is stale.

## 6. Reproducibility and data contracts
* Experiment ledger `models/runs.jsonl` (+ optional MLflow); version id is a hash of inputs, so reruns are idempotent.
* `data/contract.py` validates `foods.csv` (exact columns, id format, physical bounds, Atwater consistency warnings,
  diet↔allergen consistency, alias collisions). Runs in CI and in the retrain job; `tests/test_ops_integration.py` proves it
  rejects bad rows.
* Eval gates (`evals/check_thresholds.py`): retrieval top-1/recall, ask-vs-guess precision, extraction accuracy, planner
  constraint violations, confidence ROC-AUC/ECE.

## 7. Data stores
Relational (SQLAlchemy 2 async; SQLite default, PostgreSQL supported) with **Alembic** migrations
(`migrations/`, `alembic check` in tests proves models and migrations agree, adopts pre-Alembic databases); Redis for shared
rate limiting; JSON columns for plan payloads; LangGraph checkpoint store. Indexes on `user_id`, `log_date`,
`monitor_events(signal, created_at)`.

## 8. Delivery
Multi-stage non-root image with healthcheck; CI: ruff, mypy, tests (coverage gate), data contract, model freshness, eval
gates, `pip-audit`, container smoke tests. Kubernetes: pinned image tags (kustomize `images`), migration initContainer,
`runAsNonRoot`, read-only root FS, dropped capabilities, NetworkPolicies, probes, rollback via `kubectl rollout undo`.

## 9. Model selection: is a neural net worth it? (measured, not assumed)
`mlops/challenger.py` trains a small **PyTorch** MLP (6->8->1) with the *same* query-grouped folds and metrics as the
production scorer (`python -m planmymeals.mlops.retrain --challenger`, needs `pip install -e ".[ml]"`; torch and pandas are
offline-only and never imported when serving). Adoption rule: >= +0.02 out-of-fold ROC-AUC and no worse ECE.

Result on the current data (278 candidates, 100 queries): logistic regression ROC-AUC **0.9989**, MLP **0.9984**; the MLP
is better calibrated (ECE 0.009 vs 0.020) but AUC has no headroom, so **the logistic regression stays**. The comparison
re-runs in the weekly retrain job; if data growth ever changes the answer, the report says so. The run also prints a
pandas reliability table (predicted vs observed rate per probability bin).

## 10. Operating targets and dashboards
`docs/SLO.md` (objectives, burn-rate alerts, what model quality can and cannot claim), Grafana dashboard
`deploy/monitoring/grafana-dashboard.json` (import in Grafana; choose your Prometheus datasource), alert rules in
`deploy/monitoring/alerts.yaml`.

## Deliberately not done (and why)
* **Serving a neural model, GPU/mixed precision, ONNX export/quantisation/distillation/TensorRT of our own model:** the
  measured challenger (section 9) shows no accuracy to gain, and a 6-feature scorer has nothing to compress. If a model that
  needs them is added (e.g. a fine-tuned reranker), the path is: challenger gate -> export -> quantise -> benchmark with
  `evals/bench_retrieval.py` before shipping.
* **Dedicated vector store (pgvector/FAISS/Qdrant):** 120 vectors fit in one 120x384 float32 matrix (~180 KB); a NumPy dot
  product takes microseconds. Adopt an ANN index when the catalogue passes roughly 50k items or must be updated online.
* **gRPC/GraphQL:** one browser client and agent clients; REST + SSE + MCP fit. Add when a second internal consumer exists.
* **NoSQL feature/log store:** the access pattern is relational (per-user, per-day joins, indexed). Redis is used where it
  fits (shared counters). Revisit for high-volume event logs that outgrow `monitor_events`.
* **Feature store / Airflow / DVC:** the dataset is two small files, versioned by content hash and git; the weekly retrain
  is one command on a cron. Adopt when data volume, pipeline fan-out or team size justifies the operational cost.
* **LoRA/PEFT fine-tuning:** the LLM is used through a provider API with schema-validated outputs and a deterministic
  fallback; there is no labelled data that would justify a fine-tune.
