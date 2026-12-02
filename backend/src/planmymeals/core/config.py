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
    # "auto" -> OpenAI when a key is present, otherwise the offline rule-based analyzer.
    llm_provider: Literal["auto", "openai", "rule_based"] = "auto"
    openai_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "PMM_OPENAI_API_KEY")
    )
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2
    use_embeddings: bool = False
    embedding_model: str = "text-embedding-3-small"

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
        if self.llm_provider == "rule_based":
            return False
        if self.llm_provider == "openai" and not self.has_real_key:
            raise RuntimeError("PMM_LLM_PROVIDER=openai requires OPENAI_API_KEY")
        return self.has_real_key


_EPHEMERAL_SECRET = secrets.token_urlsafe(32)


@lru_cache
def get_settings() -> Settings:
    return Settings()
