# PlanMyMeals

[![Backend CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml)
[![Frontend CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml)

PlanMyMeals is a web app for logging meals and planning them by chat, in English and some Hinglish. Chat logging is
only useful if it saves what you meant, once. The app asks when a food is unclear, does not save a retried send twice,
and computes nutrition figures in code rather than trusting a language model's arithmetic.

![The assistant asks which dal was meant before saving it](docs/images/clarify-desktop.png)

*Offline rule-based assistant (no AI model), fictional account, captured by the
[browser test](frontend/e2e/journey.spec.ts). [Mobile view](docs/images/saved-mobile.png).*

## What you can do

- **Log meals in a sentence.** "I had two rotis and chicken for lunch" saves the rotis and asks which chicken.
- **Fix mistakes.** "Actually it was 3 rotis" or "undo that", or edit the entry on the Today page.
- **Get a meal plan** of one to seven days that respects diet, allergies and a calorie target.
- **Check progress** against calorie and macro targets.
- **Connect other agents** through the included [MCP server](docs/OPERATIONS.md#mcp-server).

## Run it

Requires Python 3.10+ and Node.js 20.9+. No API key is needed.

```bash
git clone https://github.com/yashsinghal2004/PlanMyMeals
cd PlanMyMeals/backend
python -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m planmymeals             # API on http://127.0.0.1:8000, OpenAPI docs at /docs
```

In a second terminal, from the repository root:

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev                       # web app on http://localhost:3000
```

### Use a language model (optional)

Without a key, a rule-based assistant handles common phrasings. To use a tool-calling model, set these in
`backend/.env`:

```bash
LLM_API_KEY=your-key
PMM_LLM_PROVIDER=openrouter       # or openai, xai
```

The provider then receives your messages, recent chat history and a profile summary. See
[`backend/.env.example`](backend/.env.example) for model and endpoint overrides.

### Docker

```bash
export PMM_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
docker compose up --build         # web :3000, API :8000, MCP :8001, plus Redis
```

In PowerShell, set the secret with
`$env:PMM_JWT_SECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"`.

### See failure recovery

From `backend/`, after installing:

```bash
python -m evals.demo
```

A scripted model saves a meal and then times out, the same action is retried, and another is sent eight times at once.
The script prints the database rows: each action is saved once. It needs no key or network.

## How it works

```mermaid
flowchart LR
    UI[Next.js web app] -->|proxy adds token| API[FastAPI]
    EXT[MCP clients] --> MCP[MCP server]
    API -->|chat| T[ChatTurnService<br/>replay, clarification, fallback]
    T --> A[LangGraph tool-calling agent<br/>when a model is configured]
    T --> O[Rule-based assistant<br/>no key, or model failed]
    A & O --> S[Services: tracking, planning, profile]
    API & MCP --> S
    S -->|entry + receipt, one transaction| DB[(SQLite or PostgreSQL)]
```

- **The model chooses tools and words; code decides.** Targets, portions, totals, allergy and diet filtering and plan
  verification are plain code. A reply containing an unverified calorie or macro figure is repaired or replaced.
- **Retries are safe.** Each send carries an action id, and each write stores a receipt in the same transaction. A
  repeated action returns the stored outcome instead of writing again.
- **Clarifications are stored rows.** Your answer is applied by code, without another model call.
- **Failures are reported.** If the model fails before writing, the rule-based assistant answers and says so. If it
  fails after writing, the reply lists what was saved and the model is not run again.

More: [architecture](docs/ARCHITECTURE.md) and [reliability](docs/RELIABILITY.md).

## Evaluation

Evaluation uses synthetic development scenarios created alongside the implementation. Independent evaluation and
real-user validation remain pending.

Measured on 38 synthetic development scenarios, the offline rule-based assistant (no AI model) went from 29 to 37 completed, and
from 3 cases with unwanted writes to 0. Some fixes were written after seeing those cases fail, so this shows that known
failures were fixed, not how well new phrasings work.

| Run | Completed | Cases with unwanted writes | Report |
|---|---|---|---|
| Offline assistant, before | 29/38 | 3/38 | [report](backend/evals/reports/offline_baseline_f9f1cd9_worktree/report.md) |
| Offline assistant, after | 37/38 | 0/38 | [report](backend/evals/reports/offline_2026-12-25/report.md) |
| Offline, ask-then-save scenarios | 9/9 | 0/9 | [report](backend/evals/reports/offline_clarify_2026-12-25/report.md) |
| Scripted model (tests tools and transactions, not language) | 43/43 | 0/43 | [report](backend/evals/reports/fixture_2026-12-25/report.md) |
| Real model (`openai/gpt-oss-120b`), before its fixes | 35/38 | 1/38 | [report](backend/evals/reports/live_before_fix/report.md) |
| Real model, full re-run after fixes | **not measured**: 32/38 hit errors or fallback | n/a | [note](backend/evals/reports/live_after_fix/NOT_A_MODEL_RESULT.md) |

Each row is a separate kind of run. Method, provenance and limits: [docs/EVALUATION.md](docs/EVALUATION.md).

## Tests

```bash
# from backend/
ruff check src tests evals
ruff format --check src tests evals
mypy src
pytest

# from frontend/
npm run check                     # lint, types, unit tests, production build
npx playwright install chromium   # once
npm run e2e                       # browser journey; needs the backend installed for `python`
```

[CI](.github/workflows) also runs the evaluation gates, data checks, dependency audits and container builds.

## Limitations

- There are no real-user results. A [pilot guide](docs/pilot/GUIDE.md) is ready but has not been run.
- The latest prompt has not been measured against a model on the full scenario set.
- The 120-item food catalogue is unverified sample data. An empty allergen list does not mean a food is free of
  allergens.
- The default deployment runs one replica (SQLite).

This app gives general nutrition information, **not medical or allergy advice**. Crisis and disordered-eating messages
are answered by fixed code before any model call, and plans have calorie floors. See
[safety and privacy](docs/OPERATIONS.md#safety-and-privacy).

## Documentation

| Page | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Components, agent loop, state, planning and retrieval |
| [Reliability](docs/RELIABILITY.md) | Retries, transactions, recovery |
| [Evaluation](docs/EVALUATION.md) | Scenarios, results, provenance, reproduction |
| [Operations](docs/OPERATIONS.md) | Configuration, API, MCP, monitoring, deployment |
| [ML operations](docs/MLOPS.md) and [model card](docs/MODEL_CARD.md) | Retrieval-confidence model, drift, retraining |
| [Catalogue audit](docs/CATALOG_AUDIT.md) | Food data checks and provenance |
| [Runbook](docs/RUNBOOK.md) and [SLOs](docs/SLO.md) | Operating targets and incident steps |

## License

[MIT](LICENSE), Copyright (c) 2026 Yash Singhal.
