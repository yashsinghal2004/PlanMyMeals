from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from planmymeals.core.config import Settings
from planmymeals.llm.base import FallbackLLM, LLMClient
from planmymeals.llm.local_embedder import FastEmbedEmbedder
from planmymeals.llm.openai_client import OpenAIClient, OpenAIEmbedder
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.retrieval.hybrid import Embedder


def build_llm(settings: Settings) -> LLMClient:
    if settings.use_openai:
        assert settings.openai_api_key
        primary = OpenAIClient(
            settings.openai_api_key,
            settings.resolved_model,
            settings.llm_timeout_s,
            settings.llm_max_retries,
            base_url=settings.resolved_base_url,
            native_structured_outputs=settings.native_structured_outputs,
        )
        return FallbackLLM(primary, RuleBasedLLM())
    return RuleBasedLLM()


def build_embedder(settings: Settings) -> Embedder | None:
    if not settings.use_embeddings:
        return None
    if settings.embedding_provider == "local":
        return FastEmbedEmbedder(settings.resolved_embedding_model)
    if settings.use_openai and settings.resolved_base_url is None:  # hosted embeddings: OpenAI only
        assert settings.openai_api_key
        return OpenAIEmbedder(settings.openai_api_key, settings.resolved_embedding_model, settings.llm_timeout_s)
    return None


def build_chat_model(settings: Settings) -> BaseChatModel | None:
    """The tool-calling chat model for the agent (any OpenAI-compatible endpoint), or None when no real key is set."""
    if not settings.use_openai:
        return None
    from langchain_openai import ChatOpenAI

    assert settings.openai_api_key
    return ChatOpenAI(
        model=settings.resolved_model,
        api_key=settings.openai_api_key,
        base_url=settings.resolved_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        temperature=0.2,
        stream_usage=True,
    )
