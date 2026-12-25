"""A disposable API for the browser tests: `offline` has no model, `outage` has one that cannot be reached."""

import sys
import tempfile
from pathlib import Path

import uvicorn

from planmymeals.api.app import create_app
from planmymeals.core.config import Settings

mode, port = sys.argv[1], int(sys.argv[2])
model = {"llm_provider": "rule_based"}
if mode == "outage":
    model = {
        "llm_provider": "openai",
        "openai_api_key": "not-a-real-key",
        "llm_base_url": "http://127.0.0.1:9/v1",  # the discard port: nothing answers
        "llm_max_retries": 0,
        "llm_timeout_s": 3,
    }
data = Path(tempfile.mkdtemp(prefix=f"pmm-e2e-{mode}-"))
settings = Settings(
    _env_file=None,  # never pick up a real key from backend/.env
    env="test",
    database_url=f"sqlite+aiosqlite:///{(data / 'e2e.db').as_posix()}",
    checkpoint_path=str(data / "checkpoints.sqlite"),
    jwt_secret="e2e-only-secret-e2e-only-secret-e2e",
    rate_limit_per_minute=10000,
    **model,
)
uvicorn.run(create_app(settings), host="127.0.0.1", port=port, log_level="warning")
