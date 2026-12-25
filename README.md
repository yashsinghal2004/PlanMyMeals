# PlanMyMeals

[![CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml)
[![Frontend CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml)
![Next.js](https://img.shields.io/badge/Next.js-16-black)
![Python](https://img.shields.io/badge/python-3.10%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Logging a meal by chat should save what you meant, once. PlanMyMeals turns plain-English (and some Hinglish) messages
into a food log and calorie-checked meal plans. The LLM does language understanding; code does the arithmetic, the
writes and the safety checks.

**One verified finding:** on 38 synthetic development scenarios, the offline assistant went from 29 to 37 completed, and
from 3 cases with unwanted writes to 0, after the changes described in [docs/RELIABILITY.md](docs/RELIABILITY.md)
([saved runs](backend/evals/reports)).

**One important limitation:** no real user has been evaluated and a real model only once (35/38 on the same self-written
scenarios, before the fixes it prompted; only two of its failed cases were rerun afterwards), and the food catalogue is unverified sample data. It is not medical or allergy advice.

**Proof in one command** (no key, no network): `cd backend && python -m evals.demo`

> *"I'm 28, male, 80 kg, 178 cm, moderately active, want to lose weight, vegetarian"* → daily targets  
> *"make me a meal plan"* → a one-day plan filtered by the diet and listed allergens in the sample catalogue  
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
    UI[Next.js web] -->|proxy + JWT| API[FastAPI]
    EXT[MCP clients] --> MCP[MCP server]
    API & MCP --> T[ChatTurnService<br/>replay, clarification, fallback]
    T --> A[LangGraph tool-calling agent<br/>when a model is configured]
    T --> O[Offline rule-based graph<br/>no key, or model down]
    A & O --> S[services: tracking, planning, memory]
    S -->|write + receipt, one transaction| DB[(SQLAlchemy / SQLite)]
```

Layers (dependencies point inward only): `api` → `agents` → `services` → `domain` (pure, no I/O). How a message becomes a
row, and what happens when something fails: [docs/RELIABILITY.md](docs/RELIABILITY.md). The headline number traced to
raw data: [docs/CLAIM_TRACE.md](docs/CLAIM_TRACE.md). Catalogue checks: [docs/CATALOG_AUDIT.md](docs/CATALOG_AUDIT.md). Design decisions:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation (reproducible: `python -m evals.run`)

Numbers below are produced by the harness in [`backend/evals/`](backend/evals) and enforced in CI by [`backend/evals/check_thresholds.py`](backend/evals/check_thresholds.py).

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
- Language-understanding cases (66) were written alongside the rule-based analyzer, so its 100% is a regression suite, not a generalisation benchmark. Run `python -m evals.run --llm openai` to evaluate the OpenAI analyzer on the same cases.
- Retrieval's hybrid-vs-fuzzy gain (99% vs 97%) is 2 queries out of 100; treat it as "never worse", not "proven better". Dense embeddings (`PMM_USE_EMBEDDINGS=true`) are implemented and unit-tested with a stub but not benchmarked here.
- Macro balance is the weakest area: plans overshoot protein (~+19%) and undershoot fat (~-45%) versus targets because the sample catalogue is low-fat. Calories, safety and variety are the guarantees. A macro-aware LP/ILP solver is the next step.

## Quick start

The repo is a monorepo: a **FastAPI backend** (`backend/`) and a **Next.js frontend** (`frontend/`).

```bash
git clone https://github.com/yashsinghal2004/PlanMyMeals && cd PlanMyMeals

# 1. API  -> http://127.0.0.1:8000  (OpenAPI docs at /docs)
cd backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -e ".[dev]"
python -m planmymeals

# 2. Web app  -> http://localhost:3000   (second terminal)
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

It works immediately with **no API key** (offline rule-based analyzer). To use an LLM, put `LLM_API_KEY=...` and `PMM_LLM_PROVIDER=openrouter` in `backend/.env` (free Grok via OpenRouter; `xai` and `openai` also work, see `backend/.env.example`).

**Docker (web + API + MCP + Redis)**
```bash
export PMM_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
docker compose up --build            # web :3000, API :8000, MCP :8001
```
Both images are multi-stage, run as a non-root user and have health checks.

**Developer commands** from the repo root: `make install`, `make backend`, `make frontend`, `make check` (everything CI runs), `make up`.

### How the pieces talk

The browser only ever calls the Next.js app. Next.js route handlers act as a backend-for-frontend: login stores the JWT in an
**HttpOnly, SameSite cookie** (page scripts and XSS can't read it) and `/api/v1/*` is proxied to FastAPI with the bearer token
attached server-side. No CORS configuration and no token in `localStorage`.

## API (`/api/v1`, OpenAPI at `/docs`)

| Method & path | Purpose |
|---|---|
| `POST /auth/register`, `/auth/login` | JWT auth (scrypt password hashing, rate-limited) |
| `POST /chat` | Conversational interface (onboarding, plans, logging, progress) |
| `GET/PUT /profile`, `GET /profile/targets` | Profile CRUD and computed calorie/macro targets |
| `POST /meal-plan`, `GET /meal-plan/latest` | Generate / fetch a code-checked plan |
| `GET/POST /meals`, `PATCH/DELETE /meals/{id}`, `GET /history` | Meal log. Send `Idempotency-Key` on POST so a retry cannot duplicate |
| `POST /chat/stream` | Streaming chat; `action_id` makes a resend safe |
| `GET /foods/search?q=` | Hybrid food search |
| `DELETE /me` | Right to erasure: removes the account and all data |
| `GET /health`, `GET /ready` | Liveness / readiness (checks the DB) |

## What you can ask (chat and MCP `chat_with_coach`)

Profile statements ("I'm 28, male, 80 kg..."), targets ("what are my daily targets?"), food lookups with a direct verdict
("how many calories in paneer tikka?", "is dal makhani vegan?"), suggestions ("what can I eat with 300 calories left?",
"a high protein snack"), logging ("I had 2 rotis and dal for lunch"), progress ("how much protein have I had today?"),
undo ("undo that last entry") and meal plans of 1 to 7 days ("give me a 3 day meal plan"; later days avoid repeating recent foods, and every day is checked in code). Questions never modify your profile. Anything else (general knowledge,
medical advice) is declined with what the assistant *can* do. Numbers come from the sample catalogue and code; replies
with figures the code did not produce are replaced. With no `LLM_API_KEY` a rule-based analyzer handles the phrasings above; with a key the LLM
handles free-form phrasing, and the same guardrails apply either way.

## MCP server (use PlanMyMeals from Claude Desktop, Cursor or any agent)

A second front door next to the REST API and the web chat, built on the official `mcp` SDK. External agents get
12 typed tools, 4 resources and 3 prompts, and **every guardrail still runs server-side**: crisis screen, plan gate,
calorie floors, allergy/diet filter and the plan verifier. A client LLM cannot skip them.

| Tool | Kind | Notes |
|---|---|---|
| `get_profile`, `update_profile` | read / idempotent write | invalid values rejected, never stored |
| `get_nutrition_targets` | read | BMR/TDEE/macros computed by code |
| `search_foods` | read | hybrid BM25 + fuzzy; hides foods that break the user's diet/allergies |
| `log_meal` / `log_food` | write | ambiguous foods come back as `needs_clarification`; pass `request_id` so a retry cannot duplicate |
| `get_daily_summary`, `get_history` | read | |
| `generate_meal_plan`, `get_latest_meal_plan` | write / read | unsafe requests return `status="blocked"` with reasons |
| `delete_log_entry` | destructive | own entries only |
| `chat_with_coach` | write | wraps the LangGraph assistant (`PMM_MCP_ENABLE_CHAT`) |
| `delete_my_data` | destructive | **off by default** (`PMM_MCP_ENABLE_ACCOUNT_DELETION=true`), needs exact phrase |

Design: identity comes from a verified JWT, so **no tool accepts a `user_id`** and users cannot reach each other's
data; API tokens are long-lived but revocable (only a SHA-256 digest is stored; a running stdio session re-verifies every 60 s, so revocation or account deletion takes effect without a restart); every call is rate-limited per user and audit-logged (pseudonymous user hash, tool, outcome, latency); tools
have `readOnly`/`destructive`/`idempotent` annotations and structured output schemas; server `instructions` and
prompts encode the routing policy (never estimate numbers, relay blocked results, clarify before logging).

**Local (stdio), Claude Desktop / Cursor**

```bash
pip install -e .
planmymeals-mcp token --name claude-desktop --days 90   # prompts for email/password, prints a pmm_... API token once
planmymeals-mcp revoke <token-id>                        # kill a token instantly (also dies if the account is deleted)
```

```json
{
  "mcpServers": {
    "planmymeals": {
      "command": "planmymeals-mcp",
      "args": ["stdio"],
      "env": { "PMM_MCP_TOKEN": "<pmm_ token from the step above>", "PMM_JWT_SECRET": "<same secret as the API>" }
    }
  }
}
```

**Remote (streamable HTTP, stateless, bearer JWT on every request)**

```bash
planmymeals-mcp http --host 0.0.0.0 --port 8001 --allowed-host mcp.example.com
```

Clients send `Authorization: Bearer <pmm_ token or login JWT>`. `/health` is open (liveness only, no data). Binding beyond loopback requires `--allowed-host` (DNS-rebinding
protection). The token verifier is the seam for a real OAuth 2.1 authorization server: today it validates this app's
own JWTs; for third-party client sign-in, put an IdP in front and set `PMM_MCP_ISSUER_URL` / `PMM_MCP_RESOURCE_URL`.
Set `PMM_REDIS_URL` and the per-user rate limit is shared by every replica (fixed window, fails open if Redis is down); without it the limiter is in-process.

## Production ML engineering

Reliability, monitoring and MLOps are first-class (details and rationale in [docs/MLOPS.md](docs/MLOPS.md)):

* **Resilience:** timeouts, jittered retries for transient errors only, a **circuit breaker** around the LLM provider, and graceful degradation to a deterministic path (outage drill: [postmortem](docs/postmortems/2026-12-10-llm-outage-drill.md)).
* **Model-quality observability:** Prometheus `/metrics` (RED + LLM latency/tokens/fallbacks, guardrail triggers, retrieval confidence) and OpenTelemetry traces; a [Grafana dashboard](deploy/monitoring/grafana-dashboard.json) and alert rules in `deploy/monitoring/`.
* **SLOs:** 99.5% availability and 95% of requests under 1 s, alerted by error-budget burn rate rather than raw thresholds ([docs/SLO.md](docs/SLO.md)).
* **Drift detection and retraining:** PSI on retrieval scores, outcome and intent mix, embedding-centroid shift; a deterministic, gated, versioned retraining job for a calibrated retrieval-confidence model (ROC-AUC 0.999, ECE 0.02 out-of-fold; [model card](docs/MODEL_CARD.md)), run weekly by CI. A PyTorch MLP challenger is evaluated against it on the same folds; it lost (ROC-AUC 0.9984 vs 0.9989), so the logistic regression stays (`make challenger`, needs `pip install -e ".[ml]"`).
* **Reproducibility:** content-hashed model versions with lineage, experiment ledger (+ optional MLflow), data contract for the food catalogue, Alembic migrations.
* **Inference efficiency:** query-embedding LRU cache, vectorised dense search, and an optional micro-batcher that coalesces concurrent query embeddings into one model call (`PMM_EMBEDDING_BATCH_WINDOW_MS`, off by default).
* **Operations:** [runbook](docs/RUNBOOK.md), pinned image tags, migration initContainer, rollback procedure (including rolling back a model).

What was deliberately *not* added (vector DB, gRPC/GraphQL, DVC/Airflow, LoRA) and when it would become worth it is in [docs/MLOPS.md](docs/MLOPS.md#deliberately-not-done-and-why).

Useful commands: `make check`, `make retrain`, `make challenger`, `make drift`, `make migrate`, `python -m evals.bench_retrieval`.

## Observability and deployment

- **OpenTelemetry** (vendor-neutral OTLP): set `OTEL_EXPORTER_OTLP_ENDPOINT` and the API gets automatic HTTP spans while every
  MCP tool call gets a span plus metrics (`pmm.tool.calls`, `pmm.tool.duration`, `pmm.safety.refusals`) labelled by tool and
  outcome. Spans carry a pseudonymous user hash only, never user ids or message text. Unset = zero overhead. Install with
  `pip install "planmymeals[observability]"` (already in the Docker image).
- **Kubernetes**: `kubectl apply -k deploy/k8s` (namespace, config/secret template, PVC, Redis, API + MCP deployment with
  probes and restricted pod security, ingress with TLS, default-deny network policy). Edit hostnames, image and secrets first.
  It runs one replica because the default store is SQLite on one volume; move to PostgreSQL (`planmymeals[postgres]`) before scaling out.

## Safety, security & privacy

- **Health guardrails** (`domain/safety.py`): crisis and disordered-eating messages short-circuit before any LLM call; plans are blocked for under-18s and for weight-loss at/below healthy BMI; calorie floors (1200/1500) and a 20% deficit cap; pregnancy/medical-condition notices; disclaimer on every plan.
- **Prompt-injection hygiene**: user text is wrapped as data, model output is schema-constrained and re-validated, and the LLM can never name a food outside the safe pool.
- **API hardening**: JWT (HS256, `alg=none` rejected, deleted accounts invalidated), scrypt hashing with constant-time compare and user-enumeration timing mitigation, per-IP rate limits (stricter on auth), CORS allow-list, security headers, no stack traces to clients, request-ID correlated structured logs.
- **Privacy**: per-user data isolation (tested), `DELETE /me` erases everything, with a model configured, the provider receives your messages and recent chat history, a summary of your profile (age, sex, weight, height, activity, goal, diet, allergies), today's totals, disliked foods, a flag that a health condition exists, and tool results. With no key, nothing leaves the server.

## Testing & CI

`pytest` with an 80% coverage gate: unit tests per layer, catalogue checks, planner tests across profile combinations,
security primitives, and full-stack flows including model outage, malicious model output, cross-user isolation,
retries, concurrent duplicates and persistence across restarts.
Two GitHub Actions workflows run only when their folder changes. Backend: ruff, mypy, tests on Python 3.10/3.12/3.13, the evaluation gates, the two offline agent-scenario suites, the food-catalogue data contract, a model-freshness check (the shipped model must match the data in the commit), `pip-audit`, and a Docker build + smoke test. A weekly `retrain` workflow retrains, re-runs the eval gates and opens a PR; it never deploys. Frontend: ESLint, `tsc`, Vitest, a production build, `npm audit`, and a Docker build.

## Project layout

```
backend/                       FastAPI + LangGraph service (Python)
  src/planmymeals/
    domain/      pure business logic: models, nutrition maths, safety rules, knowledge, planner (no I/O)
    retrieval/   BM25 + fuzzy + optional dense search, RRF fusion, resolve-or-ask decision
    llm/         LLM port, OpenAI structured-output client, rule-based fallback, resilience wrapper, embedding micro-batcher
    mlops/       retrain job, model registry, confidence model, metrics, PyTorch challenger, reliability report
    monitoring/  drift detection (PSI, centroid shift), event store, CLI
    services/    use-cases: auth, profile, tracking, planning, memory, tokens, chat_store (saved conversations)
    agents/      meal_agent (tool-calling LangGraph loop), offline_graph (no-key fallback), presenters, follow-ups
    tools/       the agent's tools, one module per group (profile, planning, tracking, foods, knowledge, memory)
    core/        config, security, plus agent scope (ContextVars), prompts, guardrails, history trimming
    models/      chat request/response models
    db/          SQLAlchemy 2.0 async models + repositories (all queries user-scoped)
    api/         FastAPI app factory, middleware, routes, schemas
    mcp_server/  MCP server (stdio + streamable HTTP)
  evals/         labelled datasets, harness, CI threshold gate
  tests/         unit + end-to-end tests
  Dockerfile  pyproject.toml  Makefile  .env.example
frontend/                      Next.js (App Router) + TypeScript + Tailwind
  src/app/       routes: landing, (auth)/login|register, (app)/chat|plan|dashboard|profile|privacy, api/ (BFF)
  src/components/ ui primitives, chat (streaming window, bubbles), dashboard, layout (sidebar, theme toggle)
  src/lib/       typed API client, SSE stream parser, theme, validation (zod), formatting
  src/proxy.ts   auth gate for protected routes
  tests/         Vitest + Testing Library
  Dockerfile  package.json  next.config.ts
deploy/k8s/      kustomize manifests (web, API + MCP, Redis, ingress, network policies)
deploy/monitoring/ Prometheus alert + burn-rate rules, Grafana dashboard
docs/            architecture, MLOps, SLOs, runbook, model card, postmortems, screenshots
.github/         per-app CI workflows and the weekly retrain workflow
docker-compose.yml  Makefile
```

## Limitations & roadmap

SQLite as the default store (Postgres is supported; the rate limiter is shared across replicas once `PMM_REDIS_URL` is set; Alembic migrations are in place, but the LangGraph checkpoint is still SQLite, so run one replica until that moves) · tokens are not streamed · multi-day plans are supported (`?days=N`), but there is no grocery list · macro-aware solver · USDA/IFCT-backed catalogue · photo-based logging. OpenTelemetry tracing exists; LLM-specific tracing (e.g. Langfuse) and a live user-feedback signal for online model-quality SLOs are still open.

## Disclaimer

PlanMyMeals provides general nutrition information, **not medical advice**. Consult a qualified professional before changing your diet.

## License

MIT
