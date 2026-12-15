from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from document_ingestion.document_lifecycle import (
    DocumentVersionStatus,
    PipelineIdentity,
    RegisterDocumentVersionRequest,
    build_document_version_id,
    calculate_file_sha256,
    ensure_transition_allowed,
)


def make_request(
    *,
    parser_version: str = "docling-2",
    embedding_model: str = (
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    ),
) -> RegisterDocumentVersionRequest:
    return RegisterDocumentVersionRequest(
        tenant_id="tenant-a",
        project_id="project-a",
        logical_document_id="risk-management-report",
        display_name="Risk Management Report",
        source_filename="risk-report.pdf",
        source_sha256="a" * 64,
        version_label="2.0",
        pipeline=PipelineIdentity(
            parser_version=parser_version,
            chunker_version="hybrid-v1",
            embedding_model=embedding_model,
        ),
        actor_id="test-user",
    )


def test_same_processing_identity_has_same_version_id() -> None:
    first = build_document_version_id(
        make_request()
    )
    second = build_document_version_id(
        make_request()
    )

    assert first == second


def test_parser_change_creates_new_version_id() -> None:
    original = build_document_version_id(
        make_request(parser_version="docling-2")
    )
    changed = build_document_version_id(
        make_request(parser_version="docling-3")
    )

    assert original != changed


def test_embedding_change_creates_new_version_id() -> None:
    original = build_document_version_id(
        make_request(embedding_model="model-a")
    )
    changed = build_document_version_id(
        make_request(embedding_model="model-b")
    )

    assert original != changed


def test_file_sha256_is_calculated(
    tmp_path: Path,
) -> None:
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"example-document")

    expected = hashlib.sha256(
        b"example-document"
    ).hexdigest()

    assert calculate_file_sha256(source) == expected


def test_invalid_sha256_is_rejected() -> None:
    payload = make_request().model_dump()
    payload["source_sha256"] = "not-a-sha256"

    with pytest.raises(ValidationError):
        RegisterDocumentVersionRequest.model_validate(
            payload
        )


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (
            DocumentVersionStatus.PROCESSING,
            DocumentVersionStatus.READY,
        ),
        (
            DocumentVersionStatus.READY,
            DocumentVersionStatus.ACTIVE,
        ),
        (
            DocumentVersionStatus.ACTIVE,
            DocumentVersionStatus.SUPERSEDED,
        ),
    ],
)
def test_valid_transitions_are_accepted(
    current: DocumentVersionStatus,
    target: DocumentVersionStatus,
) -> None:
    ensure_transition_allowed(
        current=current,
        target=target,
    )


@pytest.mark.parametrize(
    ("current", "target"),
    [
        (
            DocumentVersionStatus.PROCESSING,
            DocumentVersionStatus.ACTIVE,
        ),
        (
            DocumentVersionStatus.FAILED,
            DocumentVersionStatus.ACTIVE,
        ),
        (
            DocumentVersionStatus.DELETED,
            DocumentVersionStatus.READY,
        ),
        (
            DocumentVersionStatus.SUPERSEDED,
            DocumentVersionStatus.ACTIVE,
        ),
    ],
)
def test_invalid_transitions_are_rejected(
    current: DocumentVersionStatus,
    target: DocumentVersionStatus,
) -> None:
    with pytest.raises(
        ValueError,
        match="Illegal document-version transition",
    ):
        ensure_transition_allowed(
            current=current,
            target=target,
        )