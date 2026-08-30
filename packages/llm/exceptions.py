"""Exceptions raised by provider-neutral LLM integrations."""

from __future__ import annotations


class LLMError(RuntimeError):
    """Base exception for LLM integration failures."""


class LLMConfigurationError(LLMError):
    """Raised when a provider or model is not safely configured."""


class LLMProviderError(LLMError):
    """Raised when a configured provider cannot complete a request."""


class LLMInvalidResponseError(LLMError):
    """Raised when a provider response fails schema validation."""
