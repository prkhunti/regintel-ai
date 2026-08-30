"""API schemas for model discovery and per-request model selection."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LLMSelection(BaseModel):
    """Provider and model selected for answer generation."""

    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=256)


class LLMModelInfo(LLMSelection):
    """One server-allowlisted model exposed to clients."""

    id: str
    label: str
    local: bool
    configured: bool
    default: bool
    detail: str | None = None


class LLMModelCatalog(BaseModel):
    """Model choices currently exposed by the deployment."""

    default: LLMSelection
    models: list[LLMModelInfo]
