"""Project workspace API."""

from __future__ import annotations

import uuid
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from packages.schemas import ProjectCreate, ProjectRead, ProjectUpdate
from packages.schemas.common import AssessmentModule, ProjectStatus

from ..database import get_db
from ..models import AuditEvent, Project
from ..services import project_service as svc

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
async def create_project(payload: ProjectCreate, db: AsyncSession = Depends(get_db)) -> ProjectRead:
    """Create a project-scoped regulatory assessment workspace."""
    project = await svc.create_project(db, payload)
    db.add(
        AuditEvent(
            id=uuid.uuid4(),
            project_id=project.id,
            event_type="project_created",
            resource_type="project",
            resource_id=project.id,
            detail={
                "name": project.name,
                "manufacturer": project.manufacturer,
                "device_name": project.device_name,
            },
        )
    )
    await db.commit()
    return _to_read(project, document_count=0)


@router.get("", response_model=list[ProjectRead])
async def list_projects(
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    db: AsyncSession = Depends(get_db),
) -> list[ProjectRead]:
    """List available assessment projects."""
    projects = await svc.list_projects(db, skip=skip, limit=limit)
    return [_to_read(project, await svc.get_document_count(db, project.id)) for project in projects]


@router.get("/{project_id}", response_model=ProjectRead)
async def get_project(project_id: UUID, db: AsyncSession = Depends(get_db)) -> ProjectRead:
    """Get one project and its current document count."""
    project = await svc.get_project(db, project_id)
    return _to_read(project, await svc.get_document_count(db, project_id))


@router.patch("/{project_id}", response_model=ProjectRead)
async def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    db: AsyncSession = Depends(get_db),
) -> ProjectRead:
    """Update project metadata, lifecycle state, or selected modules."""
    project = await svc.update_project(db, project_id, payload)
    db.add(
        AuditEvent(
            id=uuid.uuid4(),
            project_id=project.id,
            event_type="project_updated",
            resource_type="project",
            resource_id=project.id,
            detail={"changed_fields": sorted(payload.model_fields_set)},
        )
    )
    await db.commit()
    return _to_read(project, await svc.get_document_count(db, project_id))


def _to_read(project: Project, document_count: int) -> ProjectRead:
    return ProjectRead(
        id=project.id,
        name=project.name,
        manufacturer=project.manufacturer,
        device_name=project.device_name,
        status=ProjectStatus(project.status),
        metadata=project.metadata_,
        selected_assessment_modules=[
            AssessmentModule(module) for module in project.selected_assessment_modules
        ],
        created_at=project.created_at,
        updated_at=project.updated_at,
        document_count=document_count,
    )
