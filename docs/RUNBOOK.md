# Runbook

Procedures for operating a deployment. They have not been exercised in a live service with real users.

On-call entry point for the PlanMyMeals backend. Each alert in `deploy/monitoring/alerts.yaml` links to a section here.
Dashboards: scrape `/metrics` (Prometheus) and traces via OTLP. First move in any incident: **check `/ready` and
`kubectl rollout history deploy/planmymeals`; if the incident started with a deploy, `kubectl rollout undo` first,
investigate second.**

| Signal (metric) | Healthy | Look here |
|---|---|---|
| Error ratio `pmm_http_requests_total{status=~"5.."}` | < 1% | [High error rate](#high-error-rate) |
| p95 `pmm_http_request_duration_seconds` | < 1 s (non-streaming) | [High latency](#high-latency) |
| `pmm_circuit_state{name="llm"}` | 0 | [LLM provider down](#llm-provider-down) |
| `pmm_llm_fallbacks_total` / `pmm_llm_calls_total` | < 5% | [LLM provider down](#llm-provider-down) |
| `pmm_guardrail_events_total{kind="unverified_figures"}` | ~0 | [Guardrail spike](#guardrail-spike) |
| `pmm_drift_alert` | 0 | [Drift alert](#drift-alert) |

## High error rate
1. `kubectl logs deploy/planmymeals -c api --since=15m | jq 'select(.level=="ERROR")'`; every response carries `X-Request-ID`
   and every log line has `request_id`, so one failing request can be followed end-to-end.
2. `/ready` returns 503 → database unreachable (SQLite volume full or detached: `kubectl describe pvc planmymeals-data`).
3. Started with a deploy → `kubectl rollout undo deploy/planmymeals`. Migrations are additive-only, so the previous
   image runs against the new schema.
4. Redis down is **not** an outage: the rate limiter fails open (logged as `rate limiter unavailable`).

## High latency
1. Is it the model provider? Compare `pmm_llm_latency_seconds` p95 with `pmm_http_request_duration_seconds`.
   If the provider is slow the circuit breaker opens after `PMM_LLM_BREAKER_FAILURES` consecutive failures and
   requests degrade to the deterministic path in microseconds.
2. Dense retrieval: `evals/bench_retrieval.py` shows the expected costs. A query-embedding cache miss costs one
   model call; a hit is ~free. If the cache is thrashing raise `PMM_EMBEDDING_CACHE_SIZE`.
3. CPU throttling: the container has a 512 Mi memory limit and 100 m CPU request. Check `container_cpu_cfs_throttled_*`.

## LLM provider down
Symptom: `LLMCircuitOpen` or `HighLLMFallbackRate`. **Users are still served** (rule-based language understanding,
algorithmic planner); only free-form coaching is degraded.
1. Confirm at the provider's status page; `kubectl logs ... | grep "primary LLM failed"` shows the exception class.
2. 401/403 → rotate the key: `kubectl create secret ... LLM_API_KEY`, then `kubectl rollout restart deploy/planmymeals`.
3. 429 → provider throttling; retries use full-jitter backoff and the breaker prevents a retry storm. Reduce traffic
   or switch `PMM_LLM_PROVIDER`.
4. Recovery is automatic: after `PMM_LLM_BREAKER_RECOVERY_S` one probe request is allowed; success closes the circuit.
5. Last resort: `PMM_LLM_PROVIDER=rule_based` forces the deterministic path.

## "It saved twice" or "it did not save"
Check `pmm_writes_total{outcome=~"duplicate_prevented|failed|reconciled"}` and `pmm_turns_total`. A duplicate is possible
only across different action ids: confirm the client sends `Idempotency-Key` / `request_id` and reuses it on retry.
`failed` writes are reported to the user as not saved. Deploy with `alembic upgrade head` (revision 0003 adds four
tables; its downgrade drops them and with them replay protection for in-flight retries).

## Guardrail spike
`unverified_figures` means the model wrote calories/macros that no tool returned and the reply was repaired or replaced.
Safe by construction (users never see the numbers), but it signals a model/prompt regression. Check for a recent model
or prompt change; run `python -m evals.run` and the agent tests against the new model before re-enabling.

## Drift alert
`DataDriftDetected` = PSI > 0.25 on retrieval match scores, resolve-outcome mix, or classified intents.
1. `make drift` prints the per-signal report (exit code 3 on alert).
2. Interpret: *retrieval_fuzzy/status* drift → users are asking for foods the catalogue lacks (extend `foods.csv`,
   run `make contract`); *intent* drift → product usage changed or the language model changed; *confidence* drift →
   retrieval model no longer matches traffic.
3. If the shift is genuine and benign (new feature, seasonal), re-baseline: `python -m planmymeals.monitoring.cli snapshot-baseline`.
4. If quality degraded: update data, then `make retrain` (gated; promotion is refused on regression), review the PR from
   the scheduled workflow, deploy.

## Rollback
`kubectl rollout undo deploy/planmymeals` (images are pinned in `deploy/k8s/kustomization.yaml`; never `:latest`).
Schema: `alembic downgrade -1` only if a migration itself is the cause, from a pod with the same image
(`kubectl exec`), after taking a copy of `/data`.

### Rolling back a model
The model and drift baseline ship inside the image (`data/confidence_model.json`, `data/drift_baseline.json`) and change
only through the reviewed retrain PR. To roll back: `git revert` that PR's merge commit and redeploy, or
`kubectl rollout undo` to the previous image (it carries the previous model). `pmm_model_info` shows which version is live.

## Database
Migrations: `alembic upgrade head` (run by the `migrate` initContainer). A database created before Alembic is adopted
automatically by revision 0001. SQLite on a single RWO volume ⇒ one replica; to scale out move `PMM_DATABASE_URL` to
PostgreSQL and the LangGraph checkpoint off SQLite first.

## Postmortems
Blameless, written within 3 working days of any page, using `docs/postmortems/TEMPLATE.md`. Each must end with action
items that are *guardrails* (alert, test, limit), not reminders.
