# Service level objectives

These are design targets for a deployment. None has been measured on real-user traffic.

SLOs are targets for what users experience; alerts fire on **budget burn**, not on raw thresholds. Rules live in
`deploy/monitoring/alerts.yaml`, the dashboard in `deploy/monitoring/grafana-dashboard.json`.

| SLI | Objective (30 days) | Error budget | Source |
|---|---|---|---|
| Availability: non-5xx share of requests | 99.5% | 0.5% (~3.6 h of full outage) | `pmm_http_requests_total` |
| Latency: share of non-streaming requests under 1 s | 95% | 5% | `pmm_http_request_duration_seconds` (`le="1"`) |
| Degradation: share of LLM calls served by the deterministic fallback | < 20% (alert, not a budgeted SLO) | n/a | `pmm_llm_fallbacks_total` |

The SSE chat stream is excluded from the latency SLI (its duration is the length of the answer, not a fault).
A fallback response is *correct but less rich*, so it counts as available; it is tracked separately so a provider
outage is visible even though users are still served.

## Burn-rate alerts
Burn rate = observed error ratio / budget. Each alert needs a long **and** a short window to breach (the long one
proves it is real, the short one proves it is still happening).

| Alert | Windows | Burn | Meaning | Action |
|---|---|---|---|---|
| `AvailabilityBudgetFastBurn` | 1 h and 5 m | 14.4x | 2% of the monthly budget gone in an hour | page |
| `AvailabilityBudgetSlowBurn` | 6 h and 30 m | 6x | budget gone in ~5 days | ticket |
| `LatencyBudgetFastBurn` | 1 h and 5 m | 14.4x | latency budget going 14x too fast | ticket |

## Model-quality SLOs: what we can and cannot claim
Production has **no ground-truth labels** (we never learn whether "Plain Roti" was what the user meant). So model quality
is held to two kinds of evidence, and the docs say which is which:
* **Offline, labelled:** ROC-AUC, ECE and eval-set accuracy, enforced as release gates in CI and the retrain job
  (`evals/check_thresholds.py`, `mlops/retrain.py::gate`).
* **Online, label-free proxies:** fallback rate, `unverified_figures` guardrail rate, retrieval outcome mix, confidence
  distribution and drift PSI. They detect *change*, not correctness.

If user feedback (thumbs, corrections) is ever collected, it becomes the label source for a real online quality SLO.

## Review
Revisit objectives after the first month of real traffic: they are set from engineering judgement, not measurements.
If the budget is never spent, tighten it; if it is always spent, fix the service before relaxing the target.
