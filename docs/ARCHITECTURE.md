# Architecture & design decisions

## 1. Principle: the LLM understands, code decides

LLMs are used for the one thing they are uniquely good at here, turning messy human language into a typed
structure (`TurnAnalysis`: intent, profile fields, foods eaten) and (optionally) suggesting *which foods* suit a
person. Everything with a correctness or safety requirement is plain, unit-tested code:

| Decision | Owner | Why |
|---|---|---|
| Calorie/macro targets, portions, totals | `domain/nutrition.py`, `domain/planner.py` | Deterministic, testable, no hallucinated arithmetic |
| Is this food allowed for this user? | `FoodItem.is_allowed` + `verify_plan` | A hard constraint must not depend on a prompt |
| Is this message dangerous? Is a plan permitted? | `domain/safety.py` | Runs before any LLM call; auditable |
| Which food did the user mean / should we ask? | `retrieval/hybrid.py::resolve` | Calibrated on a labelled set |
| Reply text and numbers | `graph/presenters.py` | No free-form generation of figures |

## 2. Layering

```
api  ->  graph  ->  services  ->  domain
                 ↘  db / retrieval / llm (adapters)
```
`domain` imports nothing from the rest of the app. The LLM is a **port** (`llm/base.py::LLMClient`) with three
adapters: `OpenAIClient`, `RuleBasedLLM`, and `FallbackLLM` (primary → fallback). `container.py` is the only
composition root; tests inject scripted LLMs through `create_app(settings, llm=...)`.

## 3. The plan pipeline ("propose → filter → fit → verify")

1. **Gate**: `evaluate_plan_gate` (age, BMI/goal) may refuse.
2. **Candidates**: per meal type, foods already filtered by diet + allergens.
3. **Propose**: the LLM picks foods *from those candidates only*. Failure/timeout → skip.
4. **Filter**: proposed IDs are intersected with the safe pool (the hard filter). Unknown/unsafe IDs vanish.
5. **Capacity**: `ensure_capacity` guarantees the selection can reach the meal's calorie target within 0.5–3 servings.
6. **Fit**: multiplicative scaling then greedy search on a 0.25-serving grid; objective = calorie error + protein/fat penalties; a day-level pass reallocates any gap to meals with headroom.
7. **Verify**: `verify_plan` independently re-checks diet/allergy/serving bounds. On any violation the LLM's contribution is discarded and the algorithmic plan is used (which cannot violate by construction).

The eval harness runs step 3 with an *adversarial* proposer to demonstrate steps 4 and 7 under attack.

## 4. State model

| State | Store | Lifetime |
|---|---|---|
| Users, profiles, meal logs, plans | SQLAlchemy (SQLite default, any async driver) | Durable, user-scoped queries |
| Conversation history (last 20 turns), pending clarification | LangGraph `AsyncSqliteSaver`, `thread_id = user_id` | Survives restarts; reset per fresh question |

A per-user `asyncio.Lock` serialises turns so a double-submit cannot interleave checkpoint writes. Scaling out
requires a shared checkpointer (Postgres) and a distributed lock.

## 5. Retrieval

BM25 over names+aliases, `rapidfuzz` WRatio for typo tolerance, optional dense embeddings, fused by Reciprocal
Rank Fusion (k=60). A candidate must show *evidence*: a shared token, or strict whole-string similarity ≥ 75, so
coincidental partial matches ("ramen" ~ "Rasam") never surface. Auto-resolution additionally requires that the top hit
covers ≥75% of the query tokens or is a ≥80 strict typo match: "ice cream" must not silently become "Milk".

## 6. Notable bugs found by the test/eval suite (and fixed)

| Found by | Bug |
|---|---|
| Unit test | Stemmer left "rotis"/"idlis" unstemmed (protected `is` suffix) |
| Eval harness | Fuzzy matching accepted nonsense foods ("sushi" → "Sweet Lassi") → evidence gate |
| Eval harness | Planner calorie error 11% mean / 35% p95 → capacity-aware selection + day-level rebalancing → ~1% / 2.7% |
| Eval harness | Quantity word "a" ate the first letter of "almonds" (→ "lmonds") → word-boundary fix + regression test |
| Smoke test | Placeholder `OPENAI_API_KEY` in `.env` enabled the OpenAI path with a fake key → placeholder detection |
| Smoke test | A 3-paneer day with 2× the fat target → fat-aware selection + ingredient-family variety |

## 7. Deliberate trade-offs

- **Sample catalogue, SQLite, in-memory rate limiter**: chosen so the project runs with zero infrastructure; each has a documented swap path.
- **No token streaming**: replies are assembled from structured results rather than generated, so there is nothing to stream; streaming would matter once free-form LLM prose is added.
- **`create_all` instead of Alembic**: fine for a single-schema demo; migrations are the first step before any real deployment.

## MCP interface (`backend/src/planmymeals/mcp_server/`)

A third front door beside the REST API and the web chat. It is a thin adapter: every tool calls the same services
(`ProfileService`, `TrackingService`, `PlanningService`) through the `Container`, so guardrails are not duplicated.

- **Identity**: a credential is verified into a `user_id` before any tool body runs (`identity.py`). Accepted: revocable
  `pmm_` API tokens (`services/tokens.py`, SHA-256 digest at rest, DB-checked on use) and the login JWT. Tools never take a
  user id. stdio mode pins the identity at startup and re-verifies every 60 s; HTTP mode verifies per request.
- **Cross-cutting wrapper** (`PlanMyMealsMCP.call`): rate limit, audit log (pseudonymous user hash, tool, outcome, ms),
  and error hygiene (internals never leak to the client).
- **Safety**: free text is screened by `domain.safety.screen_message`; plan requests go through `evaluate_plan_gate` and
  `verify_plan`; refusals are structured results so agents relay instead of retrying.
- **Transports**: stdio (one user per process) and stateless streamable HTTP behind DNS-rebinding protection.
- **Rate limiting**: `RateLimiter` protocol with an in-memory sliding window and a Redis fixed-window implementation
  (selected by `PMM_REDIS_URL`; fails open so a cache outage cannot take the product down).
- **Telemetry** (`core/telemetry.py`): OpenTelemetry API everywhere, SDK + OTLP exporters only when an endpoint is
  configured. Tool spans/metrics are recorded in `PlanMyMealsMCP.call`, so every tool is covered uniformly.
- **Multi-day plans**: `PlanningService.generate(days)` builds each day through the same gate + verifier, with the previous
  two days' foods passed as a soft `avoid` set for variety. Day 1 is stored as a plain plan; later days ride along in
  `extra_days`, so older readers keep working.
- **Not included**: OAuth 2.1 authorization server (use an IdP and plug it into `JwtTokenVerifier`).

## Frontend (`frontend/`)

Next.js (App Router, TypeScript, Tailwind) is a fourth front door. It holds no business logic: the assistant, safety gates and
numbers all live in the backend.

- **Backend-for-frontend.** `src/app/api/auth/[action]` exchanges credentials for the backend JWT and stores it in an
  HttpOnly, SameSite=Lax cookie (`Secure` in production). `src/app/api/v1/[...path]` proxies every other call to FastAPI and
  adds the bearer token server-side, so the browser never sees the token and no CORS setup is needed. An upstream 401 clears
  the cookie.
- **Route protection.** `src/proxy.ts` redirects unauthenticated visitors away from `/chat`, `/dashboard`, `/profile` and
  `/privacy`. It only checks that a cookie exists; the backend still verifies the token on every request.
- **Data fetching.** TanStack Query on the client; the chat screen invalidates the cache after every reply so the dashboard and
  profile reflect what the assistant just did.
- **Deployment.** `output: "standalone"` gives a small Node image. It is stateless and scales horizontally; the API stays
  private inside the cluster and only the MCP endpoint is exposed on its own host.

## Tool-calling agent (`agents/meal_agent.py`)

When a tool-calling chat model is configured (`LLM_API_KEY`, see `llm/factory.py::build_chat_model`), chat runs through a
LangGraph loop: `call_model <-> execute_tools -> verify_output`. Without a key the deterministic `offline_graph` serves
chat unchanged, so the app (and the eval harness) still runs with zero infrastructure.

"The LLM understands, code decides" still holds. The model only picks tools and phrases the reply:

| Layer | Where | What it enforces |
|---|---|---|
| Before the model | `core/guardrails.py::prepare_turn` | crisis / eating-disorder screening (no model call), health-condition memory |
| Tools | `tools/*` -> services/domain | the user is read from `core/scope.py` ContextVars (the model never sees a user id); plan gate, diet/allergen filter and `verify_plan` run inside `PlanningService`; foods only from the verified catalogue |
| Before every turn | `core/context.py::build_snapshot` | a code-built summary (profile, targets, today's totals) is given to the model; its figures count as verified |
| After the model | `core/guardrails.py::judge_reply` | a tool refusal overrides the model's words; a calorie/macro figure not found in a tool result, the snapshot, an earlier reply or the user's message gets ONE repair retry, then a safe fallback. The reply is held back until it passes |

**Cards.** Tool results are JSON with a code-built `display`. The UI shows it as a *card* (`card` event, saved in message `meta.cards`) next to the model's short message, so nothing is duplicated. Read-only context tools (`get_profile`) set `show=false`. Unit conversion (lb, ft/in) happens in `domain/units.py`, never in the model.

**Vetted guidance.** Open questions ("how can I lose weight?", "is this the right weight for me?") are answered by fixed, reviewed text in `domain/knowledge.py` (topics `weight_loss`, `healthy_weight`) that embeds the user's own computed numbers. The model calls `nutrition_knowledge` instead of improvising figures, and per-kilo guidance rates ("1.6 g/kg") are not treated as unverified amounts. A provider rate limit surfaces as a clear "assistant is busy" message.

Other details: tool budget (8 results, then no more tools; hard stop at
12); `ToolMessage` always carries `name=` so the verifier can find results; tools run sequentially because order matters
(profile before plan).

### Streaming and saved conversations
`POST /api/v1/chat/stream` returns server-sent events (`conversation`, `token`, `reset`, `replace`, `tool_start`,
`tool_end`, `card`, `done`, `error`). In agent mode the answer text arrives once, as `replace`, after verification. `done.changed` lists the data-changing tools used, so the UI refreshes the dashboard.
`services/chat_store.py` keeps conversations per user (`/api/v1/conversations`), one answer at a time per chat (409).
The frontend reads the stream through its own proxy route, so the bearer token stays in the HttpOnly cookie.
The plain `POST /api/v1/chat` (JSON) remains for the MCP server and simple clients.

### Known limits
Agent mode has no cross-session memory beyond saved conversations (the offline graph checkpoints per user); needs a
tool-capable model (free OpenRouter models may not follow tool schemas); health text is sent to the chosen provider.

## 7. Reliability and ML operations (v2.1)

`FallbackLLM` now wraps the provider in a circuit breaker; failures degrade to the deterministic path without paying a timeout per request.
Quality signals (retrieval outcome, confidence, intent mix) are recorded as scalars by `monitoring.store.Monitor`, compared to a versioned
baseline with PSI, and exported to Prometheus. The retrieval-confidence model is trained, gated, versioned and published by
`mlops/retrain.py`; it is advisory by design: the ask-vs-guess decision stays in the eval-gated `resolve()` rules because a wrong auto-log
corrupts health data. Full description: [MLOPS.md](MLOPS.md), operations: [RUNBOOK.md](RUNBOOK.md).

## Reliable writes (supersedes the pending-question state described above)

Clarifications are rows (`clarifications`), not graph state, and are answered by code for both assistants. Every turn is
claimed by a per-user action id (`actions`) and every write leaves a receipt in its own transaction (`write_receipts`);
migration `0003_reliable_writes`. See [RELIABILITY.md](RELIABILITY.md).
