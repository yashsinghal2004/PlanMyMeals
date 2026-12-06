"""Composition root: the only place where concrete implementations are wired together."""

from __future__ import annotations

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
from planmymeals.core.scope import AgentDeps
from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.session import create_engine, create_sessionmaker, init_db
from planmymeals.llm.base import LLMClient
from planmymeals.llm.factory import build_chat_model, build_embedder, build_llm
from planmymeals.retrieval.hybrid import HybridRetriever
from planmymeals.services.auth import AuthService
from planmymeals.services.chat_store import ChatStore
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
    await init_db(engine)

    catalog = FoodCatalog.from_csv(settings.food_data_path)
    retriever = HybridRetriever(catalog, build_embedder(settings))
    await retriever.build()
    llm = llm or build_llm(settings)

    Path(settings.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(settings.checkpoint_path))

    redis = None
    if settings.redis_url:
        redis = Redis.from_url(settings.redis_url, socket_timeout=1.0, socket_connect_timeout=1.0)
        stack.push_async_callback(redis.aclose)

    profiles = ProfileService(sm)
    tracking = TrackingService(sm, retriever, catalog)
    memory = MemoryService(sm, catalog)
    planning = PlanningService(sm, catalog, llm, memory=memory)
    chat_model = chat_model or build_chat_model(settings)
    chat: ChatOrchestrator | MealAgent
    if chat_model is not None:
        deps = AgentDeps(
            catalog=catalog, retriever=retriever, profiles=profiles, tracking=tracking, planning=planning, memory=memory
        )
        chat = MealAgent(chat_model, deps, name=getattr(chat_model, "model_name", "agent"))
    else:  # no tool-calling model: the deterministic offline graph keeps the app fully working
        chat = ChatOrchestrator(
            llm=llm,
            catalog=catalog,
            retriever=retriever,
            profiles=profiles,
            tracking=tracking,
            planning=planning,
            checkpointer=saver,
            memory=memory,
        )
    return Container(
        settings=settings,
        engine=engine,
        sessionmaker=sm,
        catalog=catalog,
        retriever=retriever,
        llm=llm,
        auth=AuthService(sm, settings),
        tokens=TokenService(sm),
        profiles=profiles,
        memory=memory,
        tracking=tracking,
        planning=planning,
        chat=chat,
        chat_store=ChatStore(sm),
        redis=redis,
    )
