"""Application services for assessment project workspaces."""

from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.schemas import ProjectCreate, ProjectUpdate

from ..models import Document, Project


async def create_project(db: AsyncSession, payload: ProjectCreate) -> Project:
    """Create and flush a project without committing the caller's transaction."""
    project = Project(
        name=payload.name,
        manufacturer=payload.manufacturer,
        device_name=payload.device_name,
        metadata_=payload.metadata,
        selected_assessment_modules=[str(module) for module in payload.selected_assessment_modules],
    )
    db.add(project)
    await db.flush()
    return project


async def get_project(db: AsyncSession, project_id: UUID) -> Project:
    """Return a project or raise the API's standard not-found response."""
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    return project


async def list_projects(
    db: AsyncSession, skip: int = 0, limit: int = 50
) -> list[tuple[Project, int]]:
    """Return a stable page of workspaces and their document counts in one query."""
    document_count = (
        select(func.count())
        .select_from(Document)
        .where(Document.project_id == Project.id)
        .scalar_subquery()
    )
    result = await db.execute(
        select(Project, document_count)
        .order_by(Project.created_at.desc(), Project.id.desc())
        .offset(skip)
        .limit(limit)
    )
    return [(project, count) for project, count in result.tuples()]


async def update_project(
    db: AsyncSession,
    project_id: UUID,
    payload: ProjectUpdate,
) -> Project:
    """Apply explicitly supplied project fields and flush the transaction."""
    project = await get_project(db, project_id)
    changes = payload.model_dump(exclude_unset=True)
    if "metadata" in changes:
        changes["metadata_"] = changes.pop("metadata")
    if "selected_assessment_modules" in changes:
        changes["selected_assessment_modules"] = [
            str(module) for module in changes["selected_assessment_modules"]
        ]
    if "status" in changes:
        changes["status"] = str(changes["status"])
    for field, value in changes.items():
        setattr(project, field, value)
    await db.flush()
    return project


async def get_document_count(db: AsyncSession, project_id: UUID) -> int:
    """Count documents belonging to one project."""
    result = await db.execute(
        select(func.count()).select_from(Document).where(Document.project_id == project_id)
    )
    return result.scalar_one()


async def validate_project_documents(
    db: AsyncSession,
    project_id: UUID,
    document_ids: list[UUID] | None,
) -> None:
    """Reject document filters that contain an identifier from another project."""
    await get_project(db, project_id)
    if not document_ids:
        return
    result = await db.execute(
        select(Document.id).where(
            Document.project_id == project_id,
            Document.id.in_(document_ids),
        )
    )
    matched = set(result.scalars().all())
    if matched != set(document_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="One or more documents do not belong to the selected project",
        )
