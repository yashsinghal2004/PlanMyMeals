from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from planmymeals.core.config import Settings
from planmymeals.core.metrics import Metrics
from planmymeals.llm.base import FallbackLLM, LLMClient
from planmymeals.llm.batching import BatchingEmbedder
from planmymeals.llm.local_embedder import FastEmbedEmbedder
from planmymeals.llm.openai_client import OpenAIClient, OpenAIEmbedder
from planmymeals.llm.resilience import CircuitBreaker
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.retrieval.hybrid import Embedder


def build_llm(settings: Settings, metrics: Metrics | None = None, http_client: Any = None) -> LLMClient:
    if settings.use_openai:
        assert settings.openai_api_key
        primary = OpenAIClient(
            settings.openai_api_key,
            settings.resolved_model,
            settings.llm_timeout_s,
            settings.llm_max_retries,
            base_url=settings.resolved_base_url,
            native_structured_outputs=settings.native_structured_outputs,
            metrics=metrics,
            http_client=http_client,
        )
        breaker = CircuitBreaker("llm", settings.llm_breaker_failures, settings.llm_breaker_recovery_s)
        return FallbackLLM(primary, RuleBasedLLM(), breaker, metrics)
    return RuleBasedLLM()


def build_embedder(settings: Settings) -> Embedder | None:
    inner = _build_base_embedder(settings)
    if inner is not None and settings.embedding_batch_window_ms > 0:
        return BatchingEmbedder(
            inner, window_s=settings.embedding_batch_window_ms / 1000, max_batch=settings.embedding_batch_max
        )
    return inner


def _build_base_embedder(settings: Settings) -> Embedder | None:
    if not settings.use_embeddings:
        return None
    if settings.embedding_provider == "local":
        return FastEmbedEmbedder(settings.resolved_embedding_model)
    if settings.use_openai and settings.resolved_base_url is None:  # hosted embeddings: OpenAI only
        assert settings.openai_api_key
        return OpenAIEmbedder(settings.openai_api_key, settings.resolved_embedding_model, settings.llm_timeout_s)
    return None


def build_chat_model(
    settings: Settings,
    metrics: Metrics | None = None,
    http_client: Any = None,
    http_async_client: Any = None,
) -> BaseChatModel | None:
    """The tool-calling chat model for the agent (any OpenAI-compatible endpoint), or None when no real key is set."""
    if not settings.use_openai:
        return None
    from langchain_openai import ChatOpenAI

    from planmymeals.llm.openai_client import retry_counting_client

    assert settings.openai_api_key
    return ChatOpenAI(
        model=settings.resolved_model,
        api_key=settings.openai_api_key,
        base_url=settings.resolved_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        temperature=0.2,
        stream_usage=True,
        http_client=http_client,
        http_async_client=http_async_client or retry_counting_client(metrics, "agent"),
    )
