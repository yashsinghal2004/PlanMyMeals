from __future__ import annotations

import pytest

from planmymeals.core.config import Settings


def _s(**kw):
    return Settings(_env_file=None, **kw)


@pytest.mark.parametrize("key", ["your-openai-api-key-here", "sk-your-key", "changeme", "", None])
def test_placeholder_or_missing_keys_do_not_enable_openai(key):
    assert _s(openai_api_key=key).use_openai is False


def test_real_looking_key_enables_openai():
    assert _s(openai_api_key="sk-proj-abc123").use_openai is True


def test_forced_openai_without_key_fails_fast():
    with pytest.raises(RuntimeError):
        _s(llm_provider="openai").use_openai  # noqa: B018


def test_rule_based_provider_ignores_key():
    assert _s(llm_provider="rule_based", openai_api_key="sk-proj-abc123").use_openai is False


def test_prod_requires_jwt_secret():
    with pytest.raises(RuntimeError):
        _s(env="prod").resolved_jwt_secret  # noqa: B018
    assert _s(env="prod", jwt_secret="s" * 32).resolved_jwt_secret == "s" * 32
