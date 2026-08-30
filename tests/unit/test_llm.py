"""Unit tests for model allowlisting, factories, and structured mock output."""

from __future__ import annotations

import pytest

from packages.llm import (
    LLMConfigurationError,
    ModelCatalog,
    ModelSpec,
    ProviderSettings,
    create_llm_client,
    parse_model_specs,
)
from packages.llm.clients import MockLLMClient, OllamaClient
from packages.schemas.llm_output import StructuredAnswerOutput


def test_parse_model_specs_preserves_complex_model_names() -> None:
    specs = parse_model_specs("ollama::qwen2.5:1.5b-instruct,openai_compatible::qwen/qwen3-32b")
    assert specs == (
        ModelSpec("ollama", "qwen2.5:1.5b-instruct"),
        ModelSpec("openai_compatible", "qwen/qwen3-32b"),
    )


def test_catalog_rejects_non_allowlisted_user_choice() -> None:
    default = ModelSpec("ollama", "qwen2.5:1.5b-instruct")
    catalog = ModelCatalog((default,), default)
    with pytest.raises(LLMConfigurationError, match="not enabled"):
        catalog.resolve("openai", "unapproved-model")


def test_catalog_uses_default_when_request_omits_selection() -> None:
    default = ModelSpec("ollama", "qwen2.5:1.5b-instruct")
    catalog = ModelCatalog((default,), default)
    assert catalog.resolve(None, None) == default


def test_factory_requires_server_side_openai_key() -> None:
    with pytest.raises(LLMConfigurationError, match="OpenAI is not configured"):
        create_llm_client(ModelSpec("openai", "gpt-4o-mini"), ProviderSettings())


async def test_factory_builds_local_ollama_without_api_key() -> None:
    client = create_llm_client(
        ModelSpec("ollama", "qwen2.5:1.5b-instruct"),
        ProviderSettings(ollama_base_url="http://localhost:11434"),
    )
    assert isinstance(client, OllamaClient)
    assert client.provider == "ollama"
    await client.aclose()


async def test_mock_client_returns_valid_grounded_refusal() -> None:
    client = MockLLMClient()
    output, response = await client.complete_structured(
        [{"role": "user", "content": "test"}],
        StructuredAnswerOutput,
    )
    assert output.insufficient_context is True
    assert output.answer == ""
    assert response.provider == "mock"
