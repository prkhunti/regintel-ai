"""Project workspace contracts and retrieval isolation tests."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from apps.api.app.models import Document
from packages.retrieval.dense import DenseRetriever
from packages.retrieval.sparse import _build_chunk_stmt
from packages.schemas import ProjectCreate, ProjectUpdate, QueryCreate
from packages.schemas.common import AssessmentModule, ProjectStatus


class _Embedder:
    def embed_single(self, text: str) -> list[float]:
        return [0.0, 1.0]


def test_project_schema_preserves_selected_modules() -> None:
    payload = ProjectCreate(
        name="Submission 2026",
        manufacturer="Example Medical",
        device_name="Example Device",
        selected_assessment_modules=[
            AssessmentModule.SOFTWARE_LIFECYCLE,
            AssessmentModule.CYBERSECURITY,
        ],
    )

    assert payload.selected_assessment_modules == [
        AssessmentModule.SOFTWARE_LIFECYCLE,
        AssessmentModule.CYBERSECURITY,
    ]


def test_project_schema_rejects_duplicate_modules() -> None:
    with pytest.raises(ValidationError, match="must be unique"):
        ProjectCreate(
            name="Submission 2026",
            manufacturer="Example Medical",
            device_name="Example Device",
            selected_assessment_modules=[AssessmentModule.AI, AssessmentModule.AI],
        )


def test_project_update_distinguishes_omitted_and_empty_modules() -> None:
    assert ProjectUpdate(status=ProjectStatus.ON_HOLD).model_dump(exclude_unset=True) == {
        "status": ProjectStatus.ON_HOLD
    }
    assert ProjectUpdate(selected_assessment_modules=[]).model_dump(exclude_unset=True) == {
        "selected_assessment_modules": []
    }


def test_query_requires_project_scope() -> None:
    with pytest.raises(ValidationError, match="project_id"):
        QueryCreate(user_query="Where is the update mechanism described?")


def test_dense_statement_contains_project_filter() -> None:
    project_id = uuid.uuid4()
    retriever = DenseRetriever(embedder=_Embedder(), embedding_dim=2)  # type: ignore[arg-type]

    statement = retriever._build_stmt([0.0, 1.0], 10, None, None, project_id)

    assert "documents.project_id" in str(statement)
    assert project_id in statement.compile().params.values()


def test_sparse_statement_contains_project_filter() -> None:
    project_id = uuid.uuid4()

    statement = _build_chunk_stmt([uuid.uuid4()], None, None, project_id)

    assert "documents.project_id" in str(statement)
    assert project_id in statement.compile().params.values()


def test_document_checksum_uniqueness_is_project_scoped() -> None:
    constraints = {constraint.name for constraint in Document.__table__.constraints}

    assert "uq_documents_project_checksum" in constraints
