# Operations

## Configuration

Settings come from environment variables or `backend/.env`. Every option is listed in
[`backend/.env.example`](../backend/.env.example) or `core/config.py`. The frontend needs only `BACKEND_URL`
([`frontend/.env.example`](../frontend/.env.example)).

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | Enables the model; unset runs the rule-based assistant |
| `PMM_LLM_PROVIDER` | `auto`, `openai`, `openrouter`, `xai` or `rule_based` |
| `PMM_LLM_MODEL`, `PMM_LLM_BASE_URL` | Override the provider preset |
| `PMM_ENV`, `PMM_JWT_SECRET` | The secret is required when `PMM_ENV=prod` |
| `PMM_DATABASE_URL` | Defaults to SQLite under `./data` |
| `PMM_REDIS_URL` | Shares rate limits across replicas |
| `PMM_METRICS_TOKEN` | Protects `/metrics` with a bearer token |

`docker-compose.yml` passes `LLM_API_KEY` and `PMM_LLM_PROVIDER` to the containers. To override the model or endpoint
there, add the variables to the compose file.

## API

Base path `/api/v1`; full schemas at `/docs`.

| Method and path | Purpose |
|---|---|
| `POST /auth/register`, `/auth/login` | Accounts and JWT |
| `POST /chat`, `/chat/stream` | Chat; make a resend safe with `Idempotency-Key` on `/chat` or `action_id` on `/chat/stream` |
| `GET /conversations`, `GET/PATCH/DELETE /conversations/{id}` | Saved chats |
| `POST /conversations/{id}/feedback` | Rate an answer |
| `GET/PUT /profile`, `GET /profile/targets` | Profile and computed targets |
| `POST /meal-plan` (`?days=1..7`), `GET /meal-plan/latest` | Plans |
| `GET/POST /meals`, `PATCH/DELETE /meals/{id}`, `GET /history` | Meal log; send `Idempotency-Key` on POST |
| `GET /foods/search?q=`, `GET /foods/recent` | Food lookup |
| `GET/DELETE /memory` | Remembered preferences |
| `DELETE /me` | Delete the account and its data |

`GET /health`, `GET /ready` and `GET /metrics` are at the root.

## MCP server

External agents get the same services and guardrails as the web app.

| Tool | Kind |
|---|---|
| `get_profile`, `update_profile`, `get_nutrition_targets` | Profile and targets |
| `search_foods` | Search, filtered by diet and allergies |
| `log_meal`, `log_food` | Write; pass `request_id` so a retry cannot duplicate |
| `get_daily_summary`, `get_history` | Read |
| `generate_meal_plan`, `get_latest_meal_plan` | Unsafe requests return `status="blocked"` |
| `delete_log_entry` | Destructive; own entries only |
| `chat_with_coach` | The chat assistant (`PMM_MCP_ENABLE_CHAT`) |
| `delete_my_data` | Off by default (`PMM_MCP_ENABLE_ACCOUNT_DELETION`); needs an exact phrase |

It also provides four resources and three prompts. No tool accepts a user id: identity comes from a revocable `pmm_` API
token (stored as a SHA-256 digest) or the login JWT. Calls are rate-limited and audit-logged under a pseudonymous user
hash.

**Local (stdio)**

```bash
pip install -e .
planmymeals-mcp token --name claude-desktop --days 90   # prompts for email and password, prints a token once
planmymeals-mcp revoke <token-id>
```

```json
{
  "mcpServers": {
    "planmymeals": {
      "command": "planmymeals-mcp",
      "args": ["stdio"],
      "env": { "PMM_MCP_TOKEN": "<pmm_ token>", "PMM_JWT_SECRET": "<same secret as the API>" }
    }
  }
}
```

A running stdio session re-verifies its token every 60 s.

**Remote (stateless streamable HTTP)**

```bash
planmymeals-mcp http --host 0.0.0.0 --port 8001 --allowed-host mcp.example.com
```

Clients send `Authorization: Bearer <token>`. `/health` is unauthenticated. Binding beyond loopback requires
`--allowed-host` (DNS-rebinding protection). No OAuth 2.1 authorization server is included.

## Safety and privacy

- Crisis and disordered-eating messages are answered before any model call. Plans are refused for under-18s and for
  weight loss at or below a healthy BMI, have calorie floors (1200 or 1500 kcal) and cap the deficit at 20%.
- Model output is schema-validated or verified, and a model cannot add a food outside the safe pool to a plan.
- Passwords are hashed with scrypt. JWTs use HS256 and stop working when the account is deleted. The API applies rate
  limits, a CORS allow-list and security headers.
- Data is scoped per user. `DELETE /me` removes the account and its data.
- With a model configured, the provider receives messages and recent chat history, a profile summary (age, sex, weight,
  height, activity, goal, diet, allergies), today's totals, disliked foods, a flag that a health condition exists, and
  tool results. Without a key, no chat data is sent to a model provider.

## Monitoring

- Prometheus metrics at `/metrics`, including `pmm_turns_total`, `pmm_writes_total` (with `duplicate_prevented`),
  `pmm_action_replays_total`, model latency and fallbacks, guardrail events and drift.
- OpenTelemetry over OTLP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Spans cover HTTP requests, `pmm.turn`,
  `pmm.model`, `pmm.verify`, `pmm.db.write` and MCP tool calls. Install with `pip install -e ".[observability]"`.
- Metrics and spans carry no message text or user id. `python -m evals.trace_check` checks the trace locally.
- [Grafana dashboard](../deploy/monitoring/grafana-dashboard.json), [alert rules](../deploy/monitoring/alerts.yaml),
  [SLOs](SLO.md), [runbook](RUNBOOK.md) and a [provider outage drill](postmortems/2026-12-10-llm-outage-drill.md).

## Deployment

`kubectl apply -k deploy/k8s` creates the web app, API and MCP server, Redis, ingress and network policies. Edit
hostnames, images and secrets first. It runs one replica: the database and checkpoint are SQLite on one volume. Before
scaling out, move the database to PostgreSQL (`pip install -e ".[postgres]"`) and replace the SQLite checkpointer and
in-process locks.

Migrations are Alembic (`alembic upgrade head`). Both images are multi-stage and run as a non-root user.

## CI

- **Backend:** ruff lint and format, mypy, data contract, model freshness, tests on Python 3.10, 3.12 and 3.13 with an
  80% coverage gate, evaluation gates, agent scenarios, `pip-audit` and container smoke tests.
- **Frontend:** ESLint, `tsc`, Vitest, production build, `npm audit`, browser tests and a Docker build.
- **Other:** `actionlint` on every push and PR; a weekly retrain that opens a PR and never deploys; a manual, paid
  live-model evaluation.

Useful `make` targets are in the [root](../Makefile) and [backend](../backend/Makefile) Makefiles.
