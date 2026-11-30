# PlanMyMeals

[![CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/ci.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An AI nutrition assistant that turns plain-English messages into **verified** meal plans and a **calibrated** food log.
The LLM does language understanding; **code owns every number and every safety decision**.

> *"I'm 28, male, 80 kg, 178 cm, moderately active, want to lose weight, vegetarian"* → daily targets  
> *"make me a meal plan"* → a one-day plan that provably respects diet + allergies and lands within ~1% of the calorie target  
> *"I had 2 rotis and chicken for lunch"* → asks which chicken dish, logs it, shows what's left for the day

```
> I had 2 rotis and chicken for lunch
By "chicken" did you mean:
  1. Chicken Biryani (1 plate, 480 kcal)
  2. Grilled Chicken Breast (150 g, 235 kcal)
  3. Chicken Sandwich (1 sandwich, 360 kcal)
Reply with a number, or say "skip".
> 1
Logged:
  - 2 x Plain Roti (lunch): 240 kcal
  - 1 x Chicken Biryani (lunch): 480 kcal
Today: 720 / 2255 kcal (1535 kcal left) | protein 32/144 g | carbs 100/279 g | fat 21/63 g
```

## Why this isn't "just a ChatGPT wrapper"

| Concern | What most demos do | What this project does |
|---|---|---|
| **Correctness of numbers** | Ask the LLM for calories | BMR/TDEE/macros and all portions are computed by deterministic, unit-tested code |
| **Structured output** | `json.loads()` on free text | Schema-constrained structured outputs (Pydantic) + every value re-validated as untrusted input |
| **Safety** | Hope the prompt works | "LLM proposes, code verifies": the LLM only sees a pre-filtered safe candidate pool, and an independent verifier re-checks every plan. A hostile LLM is part of the test suite |
| **Resilience** | Crashes when the API is down | Automatic fallback to an offline analyzer and algorithmic planner; the app runs with no API key at all |
| **State** | Global JSON files shared by everyone | Per-user SQL data + per-user LangGraph checkpoints in SQLite; survives restarts (tested) |
| **Retrieval** | Substring match | Hybrid BM25 + fuzzy (+ optional dense embeddings) fused with RRF, with an *ask-vs-guess* decision calibrated on a labelled set |
| **Quality evidence** | "Works well" | A reproducible evaluation harness whose thresholds gate CI |
| **Health domain** | Ignored | Crisis/eating-disorder screening, minors and underweight gating, calorie floors, capped deficits, disclaimers |

## Architecture

```mermaid
flowchart LR
    UI[Web UI / REST client] -->|JWT| API[FastAPI<br/>auth, rate limit, request IDs]
    API --> G

    subgraph G[LangGraph workflow - checkpointed per user]
        direction TB
        guard[guard<br/>safety screen] --> pend{pending<br/>question?}
        pend -->|yes| choice[resolve_choice]
        pend -->|no| analyze[analyze<br/>LLM -> TurnAnalysis]
        choice -->|not an answer| analyze
        analyze --> prof[apply_profile<br/>validate + persist]
        prof --> route{intent}
        route --> n1[profile] & n2[plan] & n3[log] & n4[progress] & n5[help]
    end

    n2 --> PL[PlanningService<br/>propose -> filter -> fit -> verify]
    n3 --> TR[TrackingService<br/>hybrid retrieval + resolve]
    PL & TR --> DB[(SQLAlchemy async<br/>users, profiles, logs, plans)]
    G --> CK[(SQLite checkpoints<br/>history + pending clarification)]
    analyze -.-> LLM{{OpenAI structured outputs}}
    analyze -.->|on any failure| RB[rule-based analyzer]
```

Layers (dependencies point inward only): `api` → `graph` → `services` → `domain` (pure, no I/O). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design decisions and trade-offs.

## Evaluation (reproducible: `python -m evals.run`)

Numbers below are produced by the harness in [`evals/`](evals) and enforced in CI by [`evals/check_thresholds.py`](evals/check_thresholds.py).

**Food retrieval**: 100 labelled queries (aliases, plurals, typos, descriptive phrases) over 120 foods

| Retriever | top-1 | recall@3 | MRR |
|---|---|---|---|
| BM25 only | 88.0% | 93.0% | 0.903 |
| Fuzzy only | 97.0% | 97.0% | 0.970 |
| **Hybrid (BM25 + fuzzy, RRF)** | **99.0%** | **100.0%** | **0.995** |

Meal-logger decision calibration: auto-resolve **precision 100%** at 95% coverage; 5/5 generic queries ("chicken", "curry") trigger a clarifying question instead of a guess; 6/6 unsupported foods are never silently logged.

**Meal planner**: 300 synthetic users (random age/sex/size/activity/goal/diet/allergies)

| Metric | Algorithmic planner | Adversarial-LLM stress test* |
|---|---|---|
| Diet/allergy violations | **0** | **0** |
| Unsafe foods proposed → blocked | n/a | **651 → 651** |
| Calorie error (mean / p95) | 0.96% / 2.7% | 1.04% / 2.2% |
| Plans within 10% of calorie target | 99.7% | 99.0% |

\*An "LLM" that proposes random foods from the *whole* catalogue, including ones unsafe for that user.

**Honest caveats**
- The catalogue is a 120-item **sample dataset** (typical-serving values compiled for demonstration), not a clinical database. Swap `foods.csv` for USDA FoodData Central / IFCT for production.
- Language-understanding cases (31) were written alongside the rule-based analyzer, so its 100% is a regression suite, not a generalisation benchmark. Run `python -m evals.run --llm openai` to evaluate the OpenAI analyzer on the same cases.
- Retrieval's hybrid-vs-fuzzy gain (99% vs 97%) is 2 queries out of 100; treat it as "never worse", not "proven better". Dense embeddings (`PMM_USE_EMBEDDINGS=true`) are implemented and unit-tested with a stub but not benchmarked here.
- Macro balance is the weakest area: plans overshoot protein (~+19%) and undershoot fat (~-45%) versus targets because the sample catalogue is low-fat. Calories, safety and variety are the guarantees. A macro-aware LP/ILP solver is the next step.

## Quick start

```bash
git clone https://github.com/yashsinghal2004/PlanMyMeals && cd PlanMyMeals
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -e ".[dev]"
python -m planmymeals                                 # http://127.0.0.1:8000  (docs at /docs)
```

It works immediately with **no API key** (offline rule-based analyzer). To use OpenAI, put `OPENAI_API_KEY=...` in `.env` (see `.env.example`).

**Docker**
```bash
export PMM_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
docker compose up --build
```
The image is multi-stage, runs as a non-root user, persists data in a volume and has a health check.

**Developer commands** (`make check` runs everything CI runs): `make lint | type | test | cov | eval | run`

## API (`/api/v1`, OpenAPI at `/docs`)

| Method & path | Purpose |
|---|---|
| `POST /auth/register`, `/auth/login` | JWT auth (scrypt password hashing, rate-limited) |
| `POST /chat` | Conversational interface (onboarding, plans, logging, progress) |
| `GET/PUT /profile`, `GET /profile/targets` | Profile CRUD and computed calorie/macro targets |
| `POST /meal-plan`, `GET /meal-plan/latest` | Generate / fetch a verified plan |
| `GET/POST /meals`, `DELETE /meals/{id}`, `GET /history` | Meal log |
| `GET /foods/search?q=` | Hybrid food search |
| `DELETE /me` | Right to erasure: removes the account and all data |
| `GET /health`, `GET /ready` | Liveness / readiness (checks the DB) |

## Safety, security & privacy

- **Health guardrails** (`domain/safety.py`): crisis and disordered-eating messages short-circuit before any LLM call; plans are blocked for under-18s and for weight-loss at/below healthy BMI; calorie floors (1200/1500) and a 20% deficit cap; pregnancy/medical-condition notices; disclaimer on every plan.
- **Prompt-injection hygiene**: user text is wrapped as data, model output is schema-constrained and re-validated, and the LLM can never name a food outside the safe pool.
- **API hardening**: JWT (HS256, `alg=none` rejected, deleted accounts invalidated), scrypt hashing with constant-time compare and user-enumeration timing mitigation, per-IP rate limits (stricter on auth), CORS allow-list, security headers, no stack traces to clients, request-ID correlated structured logs.
- **Privacy**: per-user data isolation (tested), `DELETE /me` erases everything, no user data is sent to OpenAI beyond the current message and the filtered food list.

## Testing & CI

125 tests (`pytest`, 92% coverage, 80% gate): unit tests per layer, catalogue integrity checks, property-style planner tests across 36 profile combinations, security primitives, and full-stack API flows including LLM outage, malicious LLM output, cross-user isolation, and persistence across restarts.
GitHub Actions runs ruff, mypy, tests on Python 3.10/3.12/3.13, the evaluation gates, `pip-audit`, and a Docker build + smoke test.

## Project layout

```
src/planmymeals/
  domain/      pure business logic: models, nutrition maths, safety rules, planner (no I/O)
  retrieval/   BM25 + fuzzy + optional dense search, RRF fusion, resolve-or-ask decision
  llm/         LLM port, OpenAI structured-output client, rule-based fallback, resilience wrapper
  services/    use-cases: auth, profile, tracking, planning
  graph/       LangGraph workflow, presenters
  db/          SQLAlchemy 2.0 async models + repositories (all queries user-scoped)
  api/         FastAPI app factory, middleware, routes, schemas
  web/         dependency-free single-page UI
evals/         labelled datasets, harness, CI threshold gate
tests/         unit + end-to-end tests
```

## Limitations & roadmap

Single-process rate limiter and SQLite (swap for Redis/Postgres + Alembic to scale horizontally) · tokens are not streamed · one-day plans only (no weekly planning/grocery list) · macro-aware solver · USDA/IFCT-backed catalogue · photo-based logging · LLM tracing (Langfuse/OpenTelemetry).

## Disclaimer

PlanMyMeals provides general nutrition information, **not medical advice**. Consult a qualified professional before changing your diet.

## License

MIT
