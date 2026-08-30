"""Provider-neutral interfaces and response metadata for chat models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

StructuredT = TypeVar("StructuredT", bound=BaseModel)
ChatMessage = dict[str, str]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized metadata returned by every model provider.

    Parameters
    ----------
    text
        Raw assistant text returned by the provider.
    provider
        Stable provider identifier such as ``openai`` or ``ollama``.
    model
        Provider-specific model identifier.
    prompt_tokens
        Input token count reported by the provider, or zero when unavailable.
    completion_tokens
        Output token count reported by the provider, or zero when unavailable.
    latency_ms
        End-to-end provider latency measured by the client.
    """

    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int

    @property
    def qualified_model(self) -> str:
        """Return an audit-friendly ``provider::model`` identifier."""
        return f"{self.provider}::{self.model}"


class BaseLLMClient(ABC):
    """Common asynchronous contract implemented by every chat provider."""

    def __init__(self, provider: str, model: str) -> None:
        self._provider = provider
        self._model = model

    @property
    def provider(self) -> str:
        """Return the stable provider identifier."""
        return self._provider

    @property
    def model(self) -> str:
        """Return the configured provider-specific model identifier."""
        return self._model

    async def aclose(self) -> None:
        """Release provider resources when the client owns a connection pool."""

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate a plain-text completion.

        Parameters
        ----------
        messages
            Ordered chat messages in OpenAI-compatible role/content form.
        temperature
            Sampling temperature requested from the provider.
        max_tokens
            Maximum number of output tokens.

        Returns
        -------
        LLMResponse
            Normalized response text and usage metadata.
        """

    @abstractmethod
    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        """Generate and validate a response against a Pydantic schema.

        Parameters
        ----------
        messages
            Ordered chat messages in OpenAI-compatible role/content form.
        schema
            Pydantic model defining the required response contract.
        temperature
            Sampling temperature requested from the provider.
        max_tokens
            Maximum number of output tokens.

        Returns
        -------
        tuple[StructuredT, LLMResponse]
            Validated model instance and normalized provider metadata.
        """
