from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentVersionStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    FAILED = "failed"
    DELETED = "deleted"


ALLOWED_TRANSITIONS: dict[
    DocumentVersionStatus,
    set[DocumentVersionStatus],
] = {
    DocumentVersionStatus.PROCESSING: {
        DocumentVersionStatus.READY,
        DocumentVersionStatus.FAILED,
        DocumentVersionStatus.DELETED,
    },
    DocumentVersionStatus.READY: {
        DocumentVersionStatus.ACTIVE,
        DocumentVersionStatus.FAILED,
        DocumentVersionStatus.DELETED,
    },
    DocumentVersionStatus.ACTIVE: {
        DocumentVersionStatus.SUPERSEDED,
        DocumentVersionStatus.DELETED,
    },
    DocumentVersionStatus.SUPERSEDED: {
        DocumentVersionStatus.DELETED,
    },
    DocumentVersionStatus.FAILED: {
        DocumentVersionStatus.DELETED,
    },
    DocumentVersionStatus.DELETED: set(),
}


class PipelineIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parser_version: str = Field(min_length=1)
    chunker_version: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)


class RegisterDocumentVersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    logical_document_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    source_sha256: str
    version_label: str | None = None
    pipeline: PipelineIdentity
    actor_id: str = Field(min_length=1)

    @field_validator("source_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()

        if len(normalized) != 64:
            raise ValueError(
                "source_sha256 must contain 64 characters"
            )

        try:
            int(normalized, 16)
        except ValueError as error:
            raise ValueError(
                "source_sha256 must be hexadecimal"
            ) from error

        return normalized


class DocumentVersionRecord(BaseModel):
    version_id: str
    tenant_id: str
    project_id: str
    logical_document_id: str
    source_filename: str
    source_sha256: str
    version_label: str | None
    parser_version: str
    chunker_version: str
    embedding_model: str
    status: DocumentVersionStatus
    failure_reason: str | None = None
    created_at: datetime
    ready_at: datetime | None = None
    activated_at: datetime | None = None
    superseded_at: datetime | None = None
    failed_at: datetime | None = None
    deleted_at: datetime | None = None


def calculate_file_sha256(source_path: Path) -> str:
    digest = sha256()

    with source_path.open("rb") as source_file:
        for block in iter(
            lambda: source_file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def build_document_version_id(
    request: RegisterDocumentVersionRequest,
) -> str:
    identity = "|".join(
        [
            request.tenant_id,
            request.project_id,
            request.logical_document_id,
            request.source_sha256,
            request.pipeline.parser_version,
            request.pipeline.chunker_version,
            request.pipeline.embedding_model,
        ]
    )

    return str(uuid5(NAMESPACE_URL, identity))


def ensure_transition_allowed(
    *,
    current: DocumentVersionStatus,
    target: DocumentVersionStatus,
) -> None:
    if target not in ALLOWED_TRANSITIONS[current]:
        raise ValueError(
            f"Illegal document-version transition: "
            f"{current.value} -> {target.value}"
        )