# PlanMyMeals

[![CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/backend.yml)
[![Frontend CI](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml/badge.svg)](https://github.com/yashsinghal2004/PlanMyMeals/actions/workflows/frontend.yml)
![Next.js](https://img.shields.io/badge/Next.js-16-black)
![Python](https://img.shields.io/badge/python-3.10%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Logging a meal by chat should save what you meant, once. PlanMyMeals turns plain-English (and some Hinglish) messages
into a food log and calorie-checked meal plans. A model (or a no-key rule parser) reads the message; code does the
arithmetic, the writes and the safety checks.

![An unclear dinner is asked about before the dal is saved (offline assistant, fictional account)](docs/images/clarify-desktop.png)

*Offline assistant, no AI model, fictional account. Captured by the browser test
[`journey.spec.ts`](frontend/e2e/journey.spec.ts).*

## Try it without a key

Needs Python 3.10+ and, for the one-time install, network access. The demo itself uses no key and no network.

```bash
cd backend && pip install -e ".[dev]" && python -m evals.demo
```

It makes a scripted model save a meal and then fail, retries the same action, sends one action eight times at once,
and prints the database rows: each action is saved once. (Windows PowerShell 5: run the two commands separately.)

## Measured results

Measured on 38 synthetic development scenarios, the offline assistant went from 29 to 37 completed, and from 3 cases with
unwanted writes to 0. Every scenario was written by the coding agent that changed the code.

| Run (each row is its own mode) | Completed | Cases with unwanted writes | Report |
|---|---|---|---|
| Offline assistant, before | 29/38 | 3/38 | [report](backend/evals/reports/offline_baseline_f9f1cd9_worktree/report.md) |
| Offline assistant, now | 37/38 | 0/38 | [report](backend/evals/reports/offline_2026-12-25/report.md) |
| Offline, ask-then-save rubric, now | 9/9 | 0/9 | [report](backend/evals/reports/offline_clarify_2026-12-25/report.md) |
| Scripted model (tests plumbing, not language), now | 43/43 | 0/43 | [report](backend/evals/reports/fixture_2026-12-25/report.md) |
| Real model, one run before its fixes | 35/38 | 1/38 | [report](backend/evals/reports/live_before_fix/report.md) |
| Real model, re-run after fixes | **not measured**: 32/38 hit errors or fallback | n/a | [why](backend/evals/reports/live_after_fix/NOT_A_MODEL_RESULT.md) |

**The limit that matters:** no real user and no independently written scenario has been evaluated, the latest prompt
has not been measured against a model (two cases were rechecked), and the food catalogue is unverified sample data.
This is not medical or allergy advice.

## Look closer

- **One failure traced to its fix:** [a timeout after the write](docs/RELIABILITY.md#failure-timeline); the headline
  numbers [traced to raw rows](docs/CLAIM_TRACE.md).
- **How it works:** [architecture](docs/ARCHITECTURE.md), [reliability and evaluation](docs/RELIABILITY.md),
  [catalogue audit](docs/CATALOG_AUDIT.md), [operations, API and MCP](docs/OPERATIONS.md), [MLOps](docs/MLOPS.md).
- **Pilot with people:** [guide](docs/pilot/GUIDE.md) is ready; **not run, no participants, no results**.
- **CI:** [workflows](.github/workflows) (the badges above show `main`).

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

## Safety and privacy

Crisis and disordered-eating messages are answered by code before any model call, plans have calorie floors, and each
account sees only its own data. With a model configured, the provider receives your messages, recent chat history and
a profile summary; with no key, nothing leaves the server.
[Details](docs/OPERATIONS.md#safety-security--privacy).

## Disclaimer

PlanMyMeals provides general nutrition information, **not medical advice**. Consult a qualified professional before
changing your diet.

## License

MIT
