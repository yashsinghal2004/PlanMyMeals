# Evaluation results

_Generated 2026-12-10 07:20 UTC (catalogue: 120 foods)_

## 1. Food retrieval (100 labelled queries incl. aliases, plurals, typos)

| Retriever | top-1 | recall@3 | MRR |
|---|---|---|---|
| BM25 only | 88.0% | 93.0% | 0.903 |
| Fuzzy only | 97.0% | 97.0% | 0.970 |
| Hybrid (BM25 + fuzzy, RRF) | 99.0% | 100.0% | 0.995 |

**Ask-vs-guess calibration** (what the meal logger does with a query):

- Auto-resolve precision: **100.0%** at 95.0% coverage
- Generic queries that triggered a clarifying question: **5/5**
- Unsupported foods rejected outright: **5/6**; never silently logged (rejected or asked): **6/6**

Hybrid misses:
- 'potato filled dosa' -> Plain Dosa (want Masala Dosa)

## 2. Language understanding: `rule_based (offline)` (66 cases)

- Intent accuracy: **100.0%**
- Profile-field accuracy: **100.0%**
- Meal-item exact match: **100.0%**
- p50 latency: 0.1 ms

## 3. Meal planner (300 synthetic users)

| Metric | algorithmic planner (no LLM) | adversarial LLM proposals (stress test) |
|---|---|---|
| hard constraint violations | 0 | 0 |
| unsafe foods proposed / blocked | n/a | 651 / 651 |
| plans with all 4 meals | 300/300 | 300/300 |
| calorie error, mean | 0.96% | 1.04% |
| calorie error, p95 | 2.7% | 2.2% |
| plans within 5% of calorie target | 96.7% | 98.3% |
| plans within 10% of calorie target | 99.7% | 99.0% |
| protein vs target, median | +18.5% | -15.1% |
| fat vs target, median | -45.3% | +2.9% |
| carbs vs target, median | +16.2% | +3.6% |
| distinct foods per day, median | 11 | 8 |

## 4. Retrieval-confidence model (logistic regression, out-of-fold, 278 candidates, 100 positives)

| Metric | Calibrated model | Fuzzy score alone |
|---|---|---|
| ROC-AUC | 0.9989 | 0.9822 |
| PR-AUC | 0.9982 | n/a |
| Brier score | 0.0110 | n/a |
| Expected calibration error | 0.0196 | n/a |
| Precision / recall @ 0.5 | 1.000 / 0.970 | n/a |
