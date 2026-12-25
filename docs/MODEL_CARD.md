# Model card: retrieval-confidence model

| | |
|---|---|
| **Purpose** | Estimate P(a retrieved food is the one the user meant) for monitoring, drift detection and future threshold learning. Advisory: the eval-gated `resolve()` rules still decide whether to ask or auto-log. |
| **Type** | L2-regularised logistic regression, NumPy (Newton/IRLS), standardised inputs. No GPU, <1 ms/query. |
| **Features** | `fuzzy`, `coverage`, `strict`, relative RRF score, rank, gap to runner-up (`mlops/confidence.py`). Query-relative, so stable with or without dense retrieval. |
| **Training data** | `evals/datasets/retrieval.jsonl` (100 labelled queries → 278 candidate rows, 100 positive) + `data/foods.csv`. Hand-written: aliases, plurals, typos. |
| **Evaluation** | 5-fold cross-validation **grouped by query** (no leakage), seed 7. ROC-AUC 0.9989 (fuzzy score alone: 0.9822), PR-AUC 0.9982, Brier 0.011, ECE 0.020 (`evals/results.md` §4). |
| **Gates** | ROC-AUC ≥ 0.95, ECE ≤ 0.10, must beat the fuzzy baseline (CI), and must not regress vs the promoted model (retrain job). |
| **Versioning** | `version = sha256(data, params, seed)[:10]`, written with git revision to `models/<name>/<version>/meta.json` and `runs.jsonl`; CI fails if the shipped model is stale vs the data (`make model-check`). Optional MLflow mirror (`MLFLOW_TRACKING_URI`). |
| **Limitations** | Small, curated eval set, so metrics are optimistic for real traffic (this is why drift monitoring exists). English/Indian-cuisine catalogue of 120 foods. Not used for medical decisions. |
| **Monitoring** | `pmm_retrieval_confidence`, `pmm_drift_psi{signal}`, `pmm_drift_alert{signal}`, `pmm_model_info`. |

The other models are third-party and not trained here: the chat LLM (any OpenAI-compatible endpoint) and the optional
local embedder (Snowflake Arctic Embed XS via fastembed/ONNX Runtime).
