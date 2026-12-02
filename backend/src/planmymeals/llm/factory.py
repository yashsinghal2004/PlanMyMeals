from __future__ import annotations

from planmymeals.core.config import Settings
from planmymeals.llm.base import FallbackLLM, LLMClient
from planmymeals.llm.openai_client import OpenAIClient, OpenAIEmbedder
from planmymeals.llm.rule_based import RuleBasedLLM
from planmymeals.retrieval.hybrid import Embedder


def build_llm(settings: Settings) -> LLMClient:
    if settings.use_openai:
        assert settings.openai_api_key
        primary = OpenAIClient(
            settings.openai_api_key,
            settings.llm_model,
            settings.llm_timeout_s,
            settings.llm_max_retries,
        )
        return FallbackLLM(primary, RuleBasedLLM())
    return RuleBasedLLM()


def build_embedder(settings: Settings) -> Embedder | None:
    if settings.use_embeddings and settings.use_openai:
        assert settings.openai_api_key
        return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model, settings.llm_timeout_s)
    return None
