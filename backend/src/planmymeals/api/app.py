from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from planmymeals import __version__
from planmymeals.api.middleware import RequestContextMiddleware
from planmymeals.api.routes.v1 import router as v1_router
from planmymeals.container import Container, build_container
from planmymeals.core.config import Settings, get_settings
from planmymeals.core.logging import configure_logging
from planmymeals.core.telemetry import configure_telemetry
from planmymeals.llm.base import LLMClient

log = logging.getLogger(__name__)


async def _drift_loop(container: Container, interval_s: float) -> None:
    """Periodically persist monitoring events and refresh the drift gauges. Never lets an error escape."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await container.monitor.report()
        except Exception:  # noqa: BLE001
            log.warning("drift evaluation failed", exc_info=True)


def create_app(settings: Settings | None = None, llm: LLMClient | None = None, chat_model: Any = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    settings.resolved_jwt_secret  # noqa: B018 - fail fast in prod if the secret is missing

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            container = await build_container(settings, stack, llm, chat_model)
            app.state.container = container
            drift_task = asyncio.create_task(_drift_loop(container, settings.drift_interval_s))
            log.info(
                "started",
                extra={"llm": container.llm.name, "foods": len(container.catalog), "env": settings.env},
            )
            try:
                yield
            finally:
                drift_task.cancel()
                await container.monitor.flush()  # persist buffered quality signals on graceful shutdown

    app = FastAPI(
        title="PlanMyMeals API",
        version=__version__,
        description="AI nutrition assistant with verified, constraint-aware meal plans.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,  # bearer tokens, not cookies
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Idempotency-Key"],
    )
    app.add_middleware(RequestContextMiddleware, general_limit=settings.rate_limit_per_minute)

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {"name": "PlanMyMeals API", "version": __version__, "docs": "/docs", "health": "/health"}

    @app.get("/health", tags=["system"])
    async def health() -> dict:
        return {"status": "ok", "version": __version__, "time": datetime.now(timezone.utc).isoformat()}

    @app.get("/ready", tags=["system"])
    async def ready() -> JSONResponse:
        container: Container = app.state.container
        try:
            async with container.sessionmaker() as session:
                await session.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, "database unavailable") from exc
        return JSONResponse({"status": "ready", "llm": container.llm.name, "foods": len(container.catalog)})

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(request: Request) -> Response:
        """Prometheus scrape endpoint: protect with PMM_METRICS_TOKEN and the NetworkPolicy, never expose publicly."""
        if settings.metrics_token and request.headers.get("authorization") != f"Bearer {settings.metrics_token}":
            raise HTTPException(401, "metrics token required")
        container: Container = app.state.container
        return Response(container.metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    configure_telemetry(settings, app)  # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
    app.include_router(v1_router)
    return app
