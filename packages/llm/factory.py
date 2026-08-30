"""Factory for constructing provider clients from application configuration."""

from __future__ import annotations

from dataclasses import dataclass

from .base import BaseLLMClient
from .catalog import ModelSpec
from .clients import (
    AnthropicClient,
    MockLLMClient,
    OllamaClient,
    OpenAIClient,
    OpenAICompatibleClient,
)
from .exceptions import LLMConfigurationError


@dataclass(frozen=True)
class ProviderSettings:
    """Credentials and endpoints controlled by the server deployment.

    Parameters
    ----------
    openai_api_key
        OpenAI project API key.
    anthropic_api_key
        Anthropic API key.
    ollama_base_url
        Base URL for the trusted local Ollama service.
    compatible_base_url
        Base URL for one trusted OpenAI-compatible remote endpoint.
    compatible_api_key
        API key for the compatible endpoint.
    request_timeout_s
        Provider request timeout in seconds.
    """

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_base_url: str = "http://ollama:11434"
    compatible_base_url: str | None = None
    compatible_api_key: str | None = None
    request_timeout_s: float = 120.0


def create_llm_client(
    selection: ModelSpec,
    settings: ProviderSettings,
) -> BaseLLMClient:
    """Create a provider client for an allowlisted model.

    Parameters
    ----------
    selection
        Allowlisted provider and model pair.
    settings
        Server-controlled credentials and endpoints.

    Returns
    -------
    BaseLLMClient
        Configured provider implementation.

    Raises
    ------
    LLMConfigurationError
        If the selected provider lacks required server-side configuration.
    """
    if selection.provider == "openai":
        if not settings.openai_api_key:
            raise LLMConfigurationError("OpenAI is not configured on this deployment")
        return OpenAIClient(selection.model, settings.openai_api_key)

    if selection.provider == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMConfigurationError("Anthropic is not configured on this deployment")
        return AnthropicClient(selection.model, settings.anthropic_api_key)

    if selection.provider == "ollama":
        return OllamaClient(
            selection.model,
            settings.ollama_base_url,
            settings.request_timeout_s,
        )

    if selection.provider == "openai_compatible":
        if not settings.compatible_base_url or not settings.compatible_api_key:
            raise LLMConfigurationError(
                "The OpenAI-compatible endpoint is not configured on this deployment"
            )
        return OpenAICompatibleClient(
            selection.model,
            settings.compatible_base_url,
            settings.compatible_api_key,
            settings.request_timeout_s,
        )

    if selection.provider == "mock":
        return MockLLMClient(selection.model)

    raise LLMConfigurationError(f"Unsupported LLM provider: {selection.provider!r}")
