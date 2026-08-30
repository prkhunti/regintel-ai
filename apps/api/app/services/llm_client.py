"""Backward-compatible imports for the shared provider-neutral LLM package.

New code should import from :mod:`packages.llm`. This module remains as a
small compatibility surface for existing integrations.
"""

from __future__ import annotations

import os

from packages.llm import (
    BaseLLMClient,
    LLMResponse,
    ModelSpec,
    ProviderSettings,
    create_llm_client,
)
from packages.llm.clients import (
    AnthropicClient,
    MockLLMClient,
    OllamaClient,
    OpenAIClient,
    OpenAICompatibleClient,
)


def get_llm_client(
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> BaseLLMClient:
    """Create an LLM client from legacy environment-style arguments."""
    selected_provider = (provider or os.getenv("LLM_PROVIDER") or "mock").lower()
    if selected_provider == "random":
        selected_provider = "mock"
    selected_model = model or os.getenv("LLM_MODEL") or "mock"
    if selected_provider == "mock":
        selected_model = "mock"
    settings = ProviderSettings(
        openai_api_key=api_key or os.getenv("OPENAI_API_KEY") or None,
        anthropic_api_key=api_key or os.getenv("ANTHROPIC_API_KEY") or None,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        compatible_base_url=os.getenv("OPENAI_COMPATIBLE_BASE_URL") or None,
        compatible_api_key=api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY") or None,
    )
    return create_llm_client(
        ModelSpec(provider=selected_provider, model=selected_model),
        settings,
    )


__all__ = [
    "AnthropicClient",
    "BaseLLMClient",
    "LLMResponse",
    "MockLLMClient",
    "OllamaClient",
    "OpenAIClient",
    "OpenAICompatibleClient",
    "get_llm_client",
]
