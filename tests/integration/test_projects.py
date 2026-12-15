"""Verify project counts and pagination with the migrated PostgreSQL schema."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from apps.api.app.models import Document, Project
from apps.api.app.services.project_service import list_projects


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="Run make test-integration with Compose")
async def test_project_counts_include_empty_projects_and_respect_pagination() -> None:
    engine = create_async_engine(os.environ["DATABASE_URL"])
    try:
        # Roll back all fixture rows, including on assertion failure.
        async with AsyncSession(engine) as db:
            created = datetime.now(UTC) + timedelta(days=1)
            projects = [
                Project(
                    name=f"Synthetic {i}",
                    manufacturer="Example",
                    device_name="Fixture",
                    created_at=created + timedelta(seconds=i),
                )
                for i in range(2)
            ]
            db.add_all(projects)
            await db.flush()
            db.add_all(
                Document(
                    project_id=projects[0].id,
                    title="Synthetic",
                    document_type="other",
                    source_filename="fixture.pdf",
                    checksum=str(i) * 64,
                )
                for i in range(2)
            )
            await db.flush()
            assert await list_projects(db, limit=1) == [(projects[1], 0)]
            assert await list_projects(db, skip=1, limit=1) == [(projects[0], 2)]
    finally:
        await engine.dispose()
