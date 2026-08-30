"""Provider-neutral LLM interfaces, model catalog, and client factory."""

from .base import BaseLLMClient, ChatMessage, LLMResponse
from .catalog import ModelCatalog, ModelSpec, parse_model_specs
from .exceptions import (
    LLMConfigurationError,
    LLMError,
    LLMInvalidResponseError,
    LLMProviderError,
)
from .factory import ProviderSettings, create_llm_client

__all__ = [
    "BaseLLMClient",
    "ChatMessage",
    "LLMConfigurationError",
    "LLMError",
    "LLMInvalidResponseError",
    "LLMProviderError",
    "LLMResponse",
    "ModelCatalog",
    "ModelSpec",
    "ProviderSettings",
    "create_llm_client",
    "parse_model_specs",
]
