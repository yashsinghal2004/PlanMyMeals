"""Typed application settings (12-factor: everything comes from the environment)."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PMM_", extra="ignore", populate_by_name=True)

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    # --- LLM -----------------------------------------------------------------
    # Any OpenAI-compatible endpoint works. "auto" -> OpenAI when a key is present, else the offline analyzer.
    #   openrouter -> Grok via OpenRouter (has a free tier); xai -> Grok directly (credit-based); openai -> OpenAI.
    llm_provider: Literal["auto", "openai", "openrouter", "xai", "rule_based"] = "auto"
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LLM_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY", "PMM_OPENAI_API_KEY"
        ),
    )
    llm_base_url: str | None = None  # overrides the provider preset (e.g. a self-hosted gateway)
    llm_model: str | None = None  # overrides the provider preset
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    turn_timeout_s: float = 90.0  # whole agent turn, all model and tool calls together
    llm_breaker_failures: int = 5  # consecutive failures before the circuit opens
    llm_breaker_recovery_s: float = 30.0  # cool-down before one probe request is allowed through
    host: str = "127.0.0.1"  # PMM_HOST / PMM_PORT: read from .env too, not just the process environment
    port: int = 8000
    use_embeddings: bool = False
    # "local" = fastembed/ONNX on CPU (no API key, no network after the first model download); "openai" = hosted.
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str | None = (
        None  # default: Snowflake/snowflake-arctic-embed-xs (local), text-embedding-3-small (openai)
    )

    # --- Storage -------------------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./data/planmymeals.db"
    checkpoint_path: str = "./data/checkpoints.sqlite"
    food_data_path: Path = PACKAGE_DIR / "data" / "foods.csv"

    # --- Security / API ------------------------------------------------------
    jwt_secret: str | None = None
    jwt_ttl_minutes: int = 60 * 12
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    rate_limit_per_minute: int = 60
    max_message_chars: int = 1000

    # --- Infrastructure (all optional) ----------------------------------------
    redis_url: str | None = None  # shared rate limiting across replicas, e.g. redis://redis:6379/0
    otel_endpoint: str | None = Field(  # OTLP/HTTP collector base URL; unset = telemetry is a no-op
        default=None, validation_alias=AliasChoices("OTEL_EXPORTER_OTLP_ENDPOINT", "PMM_OTEL_ENDPOINT")
    )
    otel_service_name: str = "planmymeals"
    metrics_token: str | None = None  # if set, /metrics requires "Authorization: Bearer <token>"

    # --- ML ops ----------------------------------------------------------------
    db_auto_create: bool = True  # dev/test: create tables on start. Prod: false, run `alembic upgrade head` instead
    monitoring_enabled: bool = True  # record scalar quality signals (never text) for drift detection
    drift_interval_s: float = 900.0  # how often the drift gauges are recomputed
    drift_window: int = 1000  # most recent events compared against the baseline
    drift_min_events: int = 50  # below this the report says "insufficient data" instead of guessing
    drift_psi_alert: float = 0.25  # PSI > 0.25 = significant shift (industry rule of thumb); 0.1-0.25 = watch
    confidence_model_path: Path | None = None  # override the packaged calibrated confidence model
    embedding_cache_size: int = 512  # LRU of query embeddings (deterministic, safe to cache)
    # Micro-batch concurrent query embeddings into one model call. 0 = off (the right default: a lone request would
    # only pay the wait). Enable when concurrent cache-miss lookups are common; see docs/MLOPS.md.
    embedding_batch_window_ms: int = Field(default=0, ge=0, le=200)
    embedding_batch_max: int = Field(default=32, ge=1, le=256)

    # --- MCP server ----------------------------------------------------------
    mcp_token: str | None = None  # stdio: the user's JWT (from /auth/login); identity is fixed per process
    mcp_rate_limit_per_minute: int = 60  # per user, across all tools
    mcp_enable_account_deletion: bool = False  # destructive tool is opt-in
    mcp_enable_chat: bool = True  # expose the LangGraph coach as a single "chat" tool
    mcp_issuer_url: str = "http://localhost:8000"  # authorization server advertised to HTTP clients
    mcp_resource_url: str = "http://localhost:8001/mcp"  # public URL of this MCP resource server

    @property
    def resolved_jwt_secret(self) -> str:
        if self.jwt_secret:
            return self.jwt_secret
        if self.env == "prod":
            raise RuntimeError("PMM_JWT_SECRET must be set when PMM_ENV=prod")
        # Dev/test only: ephemeral secret (tokens die on restart).
        return _EPHEMERAL_SECRET

    @property
    def has_real_key(self) -> bool:
        key = (self.openai_api_key or "").strip()
        return bool(key) and not key.lower().startswith(("your-", "sk-your", "changeme", "xxx"))

    @property
    def use_openai(self) -> bool:
        """True when a real LLM (any OpenAI-compatible provider) should be used."""
        if self.llm_provider == "rule_based":
            return False
        if self.llm_provider != "auto" and not self.has_real_key:
            raise RuntimeError(f"PMM_LLM_PROVIDER={self.llm_provider} requires an API key (LLM_API_KEY)")
        return self.has_real_key

    @property
    def resolved_base_url(self) -> str | None:
        return self.llm_base_url or _PROVIDER_PRESETS.get(self.llm_provider, (None, ""))[0]

    @property
    def resolved_model(self) -> str:
        return self.llm_model or _PROVIDER_PRESETS.get(self.llm_provider, (None, _DEFAULT_MODEL))[1]

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or _EMBEDDING_DEFAULTS[self.embedding_provider]

    @property
    def native_structured_outputs(self) -> bool:
        """Strict JSON-schema mode is only relied on for OpenAI itself; other providers get JSON mode + validation."""
        return self.resolved_base_url is None


_DEFAULT_MODEL = "gpt-4o-mini"
_EMBEDDING_DEFAULTS = {"local": "snowflake/snowflake-arctic-embed-xs", "openai": "text-embedding-3-small"}
_PROVIDER_PRESETS: dict[str, tuple[str | None, str]] = {
    "openai": (None, _DEFAULT_MODEL),
    "auto": (None, _DEFAULT_MODEL),
    "openrouter": ("https://openrouter.ai/api/v1", "baidu/ernie-5.5-flash-preview:free"),  # free tier, rate limited
    "xai": ("https://api.x.ai/v1", "grok-4-1-fast-non-reasoning"),  # direct, billed by xAI
}

_EPHEMERAL_SECRET = secrets.token_urlsafe(32)


@lru_cache
def get_settings() -> Settings:
    return Settings()
