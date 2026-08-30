"""Discover server-allowlisted chat models for the user model selector."""

from __future__ import annotations

from fastapi import APIRouter

from packages.llm import LLMProviderError, ModelSpec
from packages.llm.clients import OllamaClient
from packages.schemas import LLMModelCatalog, LLMModelInfo, LLMSelection

from ..config import get_settings

settings = get_settings()
router = APIRouter(prefix="/llm", tags=["llm"])


@router.get("/models", response_model=LLMModelCatalog)
async def list_llm_models() -> LLMModelCatalog:
    """List the model choices enabled by this deployment."""
    catalog = settings.model_catalog
    installed_ollama_models: set[str] = set()
    ollama_error: str | None = None
    if any(model.provider == "ollama" for model in catalog.models):
        probe = OllamaClient(
            model=catalog.default.model,
            base_url=settings.ollama_base_url,
            timeout_s=2.0,
        )
        try:
            installed_ollama_models = await probe.list_models()
        except LLMProviderError:
            ollama_error = "Ollama is not reachable"
        finally:
            await probe.aclose()

    models = [
        _to_model_info(
            model,
            is_default=model.id == catalog.default.id,
            installed_ollama_models=installed_ollama_models,
            ollama_error=ollama_error,
        )
        for model in catalog.models
    ]
    return LLMModelCatalog(
        default=LLMSelection(
            provider=catalog.default.provider,
            model=catalog.default.model,
        ),
        models=models,
    )


def _to_model_info(
    model: ModelSpec,
    *,
    is_default: bool,
    installed_ollama_models: set[str],
    ollama_error: str | None,
) -> LLMModelInfo:
    configured = True
    detail = None
    if model.provider == "openai":
        configured = bool(settings.openai_api_key)
        detail = None if configured else "OPENAI_API_KEY is not configured"
    elif model.provider == "anthropic":
        configured = bool(settings.anthropic_api_key)
        detail = None if configured else "ANTHROPIC_API_KEY is not configured"
    elif model.provider == "openai_compatible":
        configured = bool(
            settings.openai_compatible_base_url and settings.openai_compatible_api_key
        )
        detail = None if configured else "Compatible API endpoint is not configured"
    elif model.provider == "ollama":
        configured = model.model in installed_ollama_models
        detail = (
            None if configured else ollama_error or f"Run the Qwen model pull for {model.model}"
        )

    return LLMModelInfo(
        id=model.id,
        provider=model.provider,
        model=model.model,
        label=model.label,
        local=model.local,
        configured=configured,
        default=is_default,
        detail=detail,
    )
