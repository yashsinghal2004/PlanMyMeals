"""Composition root: the only place where concrete implementations are wired together."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from planmymeals.agents.meal_agent import MealAgent
from planmymeals.agents.offline_graph import ChatOrchestrator
from planmymeals.core.config import Settings
from planmymeals.core.metrics import Metrics
from planmymeals.core.scope import AgentDeps
from planmymeals.core.telemetry import Telemetry
from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.session import create_engine, create_sessionmaker, init_db
from planmymeals.llm.base import LLMClient
from planmymeals.llm.factory import build_chat_model, build_embedder, build_llm
from planmymeals.mlops.confidence import ConfidenceModel
from planmymeals.monitoring.drift import Baseline
from planmymeals.monitoring.store import Monitor
from planmymeals.retrieval.hybrid import HybridRetriever
from planmymeals.services.actions import ActionStore
from planmymeals.services.auth import AuthService
from planmymeals.services.chat_store import ChatStore
from planmymeals.services.chat_turns import ChatTurnService
from planmymeals.services.memory import MemoryService
from planmymeals.services.planning import PlanningService
from planmymeals.services.profile import ProfileService
from planmymeals.services.tokens import TokenService
from planmymeals.services.tracking import TrackingService


@dataclass
class Container:
    settings: Settings
    engine: AsyncEngine
    sessionmaker: async_sessionmaker
    catalog: FoodCatalog
    retriever: HybridRetriever
    llm: LLMClient
    auth: AuthService
    tokens: TokenService
    profiles: ProfileService
    memory: MemoryService
    tracking: TrackingService
    planning: PlanningService
    chat: ChatOrchestrator | MealAgent  # MealAgent when a tool-calling model is configured, else the offline graph
    chat_store: ChatStore
    metrics: Metrics
    monitor: Monitor
    actions: ActionStore
    turns: ChatTurnService
    purge_threads: Callable[..., Awaitable[None]]
    redis: Redis | None = None


async def build_container(
    settings: Settings,
    stack: AsyncExitStack,
    llm: LLMClient | None = None,
    chat_model: BaseChatModel | None = None,
) -> Container:
    engine = create_engine(settings.database_url)
    stack.push_async_callback(engine.dispose)
    sm = create_sessionmaker(engine)
    if settings.db_auto_create:  # prod runs `alembic upgrade head` as a deploy step instead
        await init_db(engine)
    metrics = Metrics()
    confidence = ConfidenceModel.load(settings.confidence_model_path)
    baseline = Baseline.load()
    if confidence is not None:
        metrics.model_info.labels("retrieval-confidence", baseline.version if baseline else "unknown").set(1)
    monitor = Monitor(
        sm,
        metrics,
        baseline,
        enabled=settings.monitoring_enabled,
        window=settings.drift_window,
        min_events=settings.drift_min_events,
        psi_alert=settings.drift_psi_alert,
    )

    catalog = FoodCatalog.from_csv(settings.food_data_path)
    retriever = HybridRetriever(
        catalog, build_embedder(settings), confidence_model=confidence, query_cache_size=settings.embedding_cache_size
    )
    await retriever.build()
    llm = llm or build_llm(settings, metrics)

    Path(settings.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(settings.checkpoint_path))
    await saver.setup()
    await saver.conn.execute("PRAGMA secure_delete=ON")  # from the first write, so erasure leaves no stale pages

    redis = None
    if settings.redis_url:
        redis = Redis.from_url(settings.redis_url, socket_timeout=1.0, socket_connect_timeout=1.0)
        stack.push_async_callback(redis.aclose)

    profiles = ProfileService(sm)
    tracking = TrackingService(sm, retriever, catalog, monitor=monitor, metrics=metrics)
    memory = MemoryService(sm, catalog)
    planning = PlanningService(sm, catalog, llm, memory=memory)
    chat_model = chat_model or build_chat_model(settings, metrics)
    offline = ChatOrchestrator(  # always built: it is both the no-key mode and the fallback when the model fails
        llm=llm,
        catalog=catalog,
        retriever=retriever,
        profiles=profiles,
        tracking=tracking,
        planning=planning,
        checkpointer=saver,
        memory=memory,
    )
    chat: ChatOrchestrator | MealAgent = offline
    if chat_model is not None:
        deps = AgentDeps(
            catalog=catalog, retriever=retriever, profiles=profiles, tracking=tracking, planning=planning, memory=memory
        )
        chat = MealAgent(chat_model, deps, name=getattr(chat_model, "model_name", "agent"), metrics=metrics)

    async def purge_threads(user_id: str, conversations: list[str], *, whole_user: bool = True) -> None:
        threads = [f"{user_id}:{c}" for c in conversations] + ([user_id] if whole_user else [])
        for thread in threads:
            await saver.adelete_thread(thread)
        await saver.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    chat_store = ChatStore(sm)
    actions = ActionStore(sm)
    turns = ChatTurnService(
        bot=chat,
        offline=offline,
        actions=actions,
        chat_store=chat_store,
        tracking=tracking,
        profiles=profiles,
        catalog=catalog,
        metrics=metrics,
        telemetry=Telemetry(),
        on_intent=monitor.record_intent,
        timeout_s=settings.turn_timeout_s,
    )
    stack.push_async_callback(turns.drain)
    return Container(
        settings=settings,
        engine=engine,
        sessionmaker=sm,
        catalog=catalog,
        retriever=retriever,
        llm=llm,
        auth=AuthService(sm, settings, purge_threads),
        tokens=TokenService(sm),
        profiles=profiles,
        memory=memory,
        tracking=tracking,
        planning=planning,
        chat=chat,
        chat_store=chat_store,
        metrics=metrics,
        monitor=monitor,
        actions=actions,
        turns=turns,
        purge_threads=purge_threads,
        redis=redis,
    )
