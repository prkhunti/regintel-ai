"""Schemas for project-scoped regulatory assessment workspaces."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from .common import AssessmentModule, ProjectStatus


class ProjectCreate(BaseModel):
    """Fields accepted when creating an assessment project."""

    name: str = Field(min_length=1, max_length=256)
    manufacturer: str = Field(min_length=1, max_length=256)
    device_name: str = Field(min_length=1, max_length=256)
    metadata: dict = Field(default_factory=dict)
    selected_assessment_modules: list[AssessmentModule] = Field(default_factory=list)

    @field_validator("selected_assessment_modules")
    @classmethod
    def _modules_are_unique(cls, modules: list[AssessmentModule]) -> list[AssessmentModule]:
        if len(modules) != len(set(modules)):
            raise ValueError("Assessment modules must be unique")
        return modules


class ProjectUpdate(BaseModel):
    """Mutable project fields; omitted values remain unchanged."""

    name: str | None = Field(default=None, min_length=1, max_length=256)
    manufacturer: str | None = Field(default=None, min_length=1, max_length=256)
    device_name: str | None = Field(default=None, min_length=1, max_length=256)
    status: ProjectStatus | None = None
    metadata: dict | None = None
    selected_assessment_modules: list[AssessmentModule] | None = None

    @field_validator("selected_assessment_modules")
    @classmethod
    def _modules_are_unique(
        cls, modules: list[AssessmentModule] | None
    ) -> list[AssessmentModule] | None:
        if modules is not None and len(modules) != len(set(modules)):
            raise ValueError("Assessment modules must be unique")
        return modules


class ProjectRead(BaseModel):
    """Complete project workspace representation."""

    id: UUID
    name: str
    manufacturer: str
    device_name: str
    status: ProjectStatus
    metadata: dict = Field(default_factory=dict)
    selected_assessment_modules: list[AssessmentModule] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    document_count: int = 0

    model_config = {"from_attributes": True}
