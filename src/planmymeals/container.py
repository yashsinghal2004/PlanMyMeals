"""Composition root: the only place where concrete implementations are wired together."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from planmymeals.core.config import Settings
from planmymeals.data.catalog import FoodCatalog
from planmymeals.db.session import create_engine, create_sessionmaker, init_db
from planmymeals.graph.workflow import ChatOrchestrator
from planmymeals.llm.base import LLMClient
from planmymeals.llm.factory import build_embedder, build_llm
from planmymeals.retrieval.hybrid import HybridRetriever
from planmymeals.services.auth import AuthService
from planmymeals.services.planning import PlanningService
from planmymeals.services.profile import ProfileService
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
    profiles: ProfileService
    tracking: TrackingService
    planning: PlanningService
    chat: ChatOrchestrator


async def build_container(settings: Settings, stack: AsyncExitStack, llm: LLMClient | None = None) -> Container:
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

    profiles = ProfileService(sm)
    tracking = TrackingService(sm, retriever, catalog)
    planning = PlanningService(sm, catalog, llm)
    chat = ChatOrchestrator(
        llm=llm, catalog=catalog, profiles=profiles, tracking=tracking, planning=planning, checkpointer=saver
    )
    return Container(
        settings=settings,
        engine=engine,
        sessionmaker=sm,
        catalog=catalog,
        retriever=retriever,
        llm=llm,
        auth=AuthService(sm, settings),
        profiles=profiles,
        tracking=tracking,
        planning=planning,
        chat=chat,
    )
