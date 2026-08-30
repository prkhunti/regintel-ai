"""Allowlisted model catalog used for safe per-request model selection."""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import LLMConfigurationError

SUPPORTED_PROVIDERS = frozenset({"openai", "anthropic", "ollama", "openai_compatible", "mock"})


@dataclass(frozen=True)
class ModelSpec:
    """A provider and model pair exposed to API users.

    Parameters
    ----------
    provider
        Stable provider identifier.
    model
        Provider-specific model identifier.
    """

    provider: str
    model: str

    @property
    def id(self) -> str:
        """Return the canonical ``provider::model`` catalog identifier."""
        return f"{self.provider}::{self.model}"

    @property
    def label(self) -> str:
        """Return a readable label suitable for a model selector."""
        provider_label = {
            "openai": "OpenAI",
            "anthropic": "Anthropic",
            "ollama": "Local",
            "openai_compatible": "Compatible API",
            "mock": "Offline test",
        }.get(self.provider, self.provider.replace("_", " ").title())
        return f"{provider_label} · {self.model}"

    @property
    def local(self) -> bool:
        """Return whether the model runs without a paid remote API."""
        return self.provider in {"ollama", "mock"}


def parse_model_specs(value: str) -> tuple[ModelSpec, ...]:
    """Parse a comma-separated ``provider::model`` allowlist.

    Parameters
    ----------
    value
        Comma-separated catalog entries. Model identifiers may contain slashes
        and colons because only the first ``::`` sequence is treated as a separator.

    Returns
    -------
    tuple[ModelSpec, ...]
        Deduplicated model specifications in declaration order.

    Raises
    ------
    LLMConfigurationError
        If an entry is malformed or names an unsupported provider.
    """
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for raw_entry in value.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        provider, separator, model = entry.partition("::")
        provider = provider.strip().lower()
        model = model.strip()
        if not separator or not provider or not model:
            raise LLMConfigurationError(
                f"Invalid LLM model entry {entry!r}; expected provider::model"
            )
        if provider not in SUPPORTED_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
            raise LLMConfigurationError(
                f"Unsupported LLM provider {provider!r}; choose one of: {supported}"
            )
        spec = ModelSpec(provider=provider, model=model)
        if spec.id not in seen:
            specs.append(spec)
            seen.add(spec.id)
    if not specs:
        raise LLMConfigurationError("LLM_ALLOWED_MODELS must contain at least one model")
    return tuple(specs)


class ModelCatalog:
    """Resolve user model choices against a server-controlled allowlist.

    Parameters
    ----------
    models
        Model specifications that users are allowed to select.
    default
        Default provider/model pair used when the request omits a selection.
    """

    def __init__(self, models: tuple[ModelSpec, ...], default: ModelSpec) -> None:
        self._models = models
        self._by_id = {model.id: model for model in models}
        if default.id not in self._by_id:
            raise LLMConfigurationError(
                f"Default model {default.id!r} is not present in LLM_ALLOWED_MODELS"
            )
        self._default = self._by_id[default.id]

    @property
    def models(self) -> tuple[ModelSpec, ...]:
        """Return all allowlisted models in display order."""
        return self._models

    @property
    def default(self) -> ModelSpec:
        """Return the configured default model."""
        return self._default

    def resolve(self, provider: str | None, model: str | None) -> ModelSpec:
        """Resolve an optional request selection.

        Parameters
        ----------
        provider
            Requested provider, or ``None`` to use the default.
        model
            Requested model, or ``None`` to use the default.

        Returns
        -------
        ModelSpec
            Allowlisted model selection.

        Raises
        ------
        LLMConfigurationError
            If only half a selection is supplied or the pair is not allowlisted.
        """
        if provider is None and model is None:
            return self._default
        if not provider or not model:
            raise LLMConfigurationError(
                "Both llm.provider and llm.model are required when selecting a model"
            )
        model_id = f"{provider.lower()}::{model}"
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            raise LLMConfigurationError(
                f"Model {model_id!r} is not enabled by this deployment"
            ) from exc
