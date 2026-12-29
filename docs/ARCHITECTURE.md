# Architecture

## Principle: the model understands, code decides

A language model turns free-form messages into tool calls or typed structures, phrases replies and can suggest foods
for a plan. Everything with a correctness or safety requirement is tested code.

| Decision | Owner |
|---|---|
| Calorie and macro targets, portions, totals | `domain/nutrition.py`, `domain/planner.py` |
| Whether a food is allowed for this user | `FoodItem.is_allowed`, `verify_plan` |
| Whether a message is dangerous or a plan permitted | `domain/safety.py`, before any model call |
| Which food was meant, or whether to ask | `retrieval/hybrid.py::resolve` |
| Result cards and rule-based replies | `tools/`, `agents/presenters.py` |

## Components and layers

The REST API, web chat and MCP server call the same services, so guardrails are not duplicated. `container.py` is the
composition root; tests inject scripted models through `create_app`. `domain/` performs no I/O. `db/`, `retrieval/` and
`llm/` are adapters.

Source lives in `backend/src/planmymeals/`:

| Package | Contents |
|---|---|
| `api/` | FastAPI app, middleware, routes, schemas |
| `agents/` | Tool-calling agent, rule-based assistant, presenters, follow-ups, corrections |
| `tools/` | The agent's tools |
| `services/` | Chat turns, actions, tracking, planning, profile, memory, auth, tokens, saved chats |
| `domain/` | Models, nutrition maths, safety rules, vetted guidance, planner |
| `retrieval/` | BM25, fuzzy and optional dense search |
| `llm/` | Model clients, fallback, circuit breaker, embeddings |
| `core/` | Configuration, security, guardrails, prompts, history, metrics |
| `db/` | SQLAlchemy models and user-scoped repositories |
| `mcp_server/` | MCP server over stdio and streamable HTTP |
| `mlops/`, `monitoring/` | Confidence model, retraining, drift |

## Chat turn

`services/chat_turns.py::ChatTurnService` handles every chat message in this order:

1. Replay the stored outcome if the action id was already handled.
2. Apply the answer to an open clarification in code.
3. Otherwise run the tool-calling agent, if a model is configured, or the rule-based assistant.

Write guarantees are described in [reliability](RELIABILITY.md).

### Tool-calling agent

`agents/meal_agent.py` is a LangGraph loop: `call_model` and `execute_tools`, then `verify_output`.

| Stage | Where | Enforces |
|---|---|---|
| Before the model | `core/guardrails.py::prepare_turn` | Crisis and eating-disorder screening without a model call; health-condition memory |
| Context | `core/context.py::build_snapshot` | A code-built summary of profile, targets and today's totals |
| Tools | `tools/` | The user comes from `core/scope.py`, never from the model; foods come from the catalogue; plans pass the gate, filters and `verify_plan` |
| After the model | `core/guardrails.py::judge_reply` | A tool refusal overrides the model; a calorie or macro figure with no verified source gets one repair attempt, then a safe fallback |

After eight tool results the model must answer without more tools. Tools run sequentially because order matters
(profile before plan). Tool results include a code-built `display` that the UI renders as a card beside the reply.
Open questions such as "how can I lose weight?" use fixed text from `domain/knowledge.py` filled with the user's
computed numbers.

`POST /api/v1/chat/stream` returns server-sent events. In agent mode the answer arrives once, after verification,
so model tokens are not streamed. `services/chat_store.py` keeps conversations per user and allows one answer at a time
per chat (409 otherwise).

## Meal plans

1. **Gate:** `evaluate_plan_gate` may refuse (age, BMI and goal).
2. **Candidates:** per meal type, already filtered by diet and allergens.
3. **Propose:** the model picks from those candidates; on failure or timeout this step is skipped.
4. **Filter:** proposed ids are intersected with the safe pool.
5. **Capacity:** the selection is extended until it can reach the calorie target within 0.5 to 3 servings.
6. **Fit:** scaling and a greedy search on a 0.25-serving grid, then a day-level reallocation.
7. **Verify:** `verify_plan` re-checks diet, allergies and serving bounds. A violation discards the model's proposal.

Multi-day plans build each day through the same steps and discourage repeating the previous two days' foods.

## Food retrieval

BM25 over names and aliases, `rapidfuzz` for typos and optional dense embeddings are combined with Reciprocal Rank
Fusion (k=60). A candidate needs a shared token or whole-string similarity of at least 75, so "ramen" does not surface
"Rasam". Automatic selection also requires coverage of at least 75% of query tokens or a strict typo match of 80, so
"ice cream" does not become "Milk".

The [confidence model](MODEL_CARD.md) is advisory. The decision to ask or log stays in the tested `resolve()` rules
because a wrong automatic entry corrupts the user's records.

## State

| State | Store |
|---|---|
| Users, profiles, meal logs, plans, conversations, memory | SQLAlchemy (SQLite by default, PostgreSQL supported) |
| Actions, write receipts, clarifications | Same database; `actions.py` holds the action lease |
| Rule-based assistant's graph state | LangGraph SQLite checkpointer |

The checkpointer is SQLite and the per-user locks are in-process, so the provided deployment runs one replica.

## Frontend

Next.js (App Router, TypeScript, Tailwind) holds no business logic.

- Route handlers under `src/app/api/` act as a backend-for-frontend. The JWT is kept in an HttpOnly, SameSite=Lax
  cookie (`Secure` in production), and the bearer token is added server-side. The browser needs no CORS setup.
- `src/proxy.ts` redirects visitors without a cookie away from signed-in pages. The backend verifies the token on every
  request.
- TanStack Query refreshes the dashboard and profile after each assistant reply.

## Known limits

- Agent mode needs a model that follows tool schemas; some free models may not.
- Agent mode's context comes from the saved conversation and the profile summary; long histories are trimmed.
- With a model configured, health-related text is sent to that provider.
