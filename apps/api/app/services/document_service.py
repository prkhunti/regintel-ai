"""DB operations for the document ingestion domain."""

from __future__ import annotations

import uuid as _uuid
from pathlib import Path
from uuid import UUID

from fastapi import HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from packages.schemas import (  # noqa: F401 — re-exported for router convenience
    ChunkRead,
    DocumentCreate,
    DocumentRead,
    DocumentSummary,
)
from packages.schemas.common import ProcessingStatus

from ..config import get_settings
from ..models import Chunk, Document
from .project_service import get_project

settings = get_settings()


async def save_upload(file: UploadFile) -> Path:
    """Persist uploaded file to the configured upload directory.

    Prefixes the filename with a UUID so concurrent uploads of files with
    the same name do not overwrite each other.
    """
    source_name = Path(file.filename or "upload.pdf").name
    safe_name = f"{_uuid.uuid4().hex}_{source_name}"
    dest = settings.upload_path / safe_name
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > settings.max_file_size_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds the {settings.max_file_size_mb} MB upload limit",
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest


async def create_document(
    db: AsyncSession,
    payload: DocumentCreate,
    file_path: Path,
) -> Document:
    await get_project(db, payload.project_id)
    doc = Document(
        project_id=payload.project_id,
        title=payload.title,
        document_type=payload.document_type,
        version=payload.version,
        source_filename=payload.source_filename,
        # Use a unique placeholder so concurrent uploads don't collide on the
        # unique checksum constraint. The worker replaces this with the real
        # SHA-256 once parsing is complete.
        checksum=f"pending-{_uuid.uuid4().hex}",
        status=ProcessingStatus.PENDING,
        metadata_={"file_path": str(file_path)},
    )
    db.add(doc)
    await db.flush()  # get the generated ID
    return doc


async def get_document(db: AsyncSession, project_id: UUID, document_id: UUID) -> Document:
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.project_id == project_id,
        )
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc


async def list_documents(
    db: AsyncSession,
    project_id: UUID,
    skip: int = 0,
    limit: int = 50,
) -> list[Document]:
    await get_project(db, project_id)
    result = await db.execute(
        select(Document)
        .where(Document.project_id == project_id)
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all())


async def list_chunks(
    db: AsyncSession,
    project_id: UUID,
    document_id: UUID,
    skip: int = 0,
    limit: int = 100,
) -> list[Chunk]:
    await get_document(db, project_id, document_id)  # 404 if missing or outside project
    result = await db.execute(
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index)
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_chunk_count(db: AsyncSession, document_id: UUID) -> int:
    result = await db.execute(select(func.count()).where(Chunk.document_id == document_id))
    return result.scalar_one()
