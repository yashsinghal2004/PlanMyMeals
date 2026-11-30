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
