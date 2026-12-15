import numpy as np
import pytest

from document_ingestion.models import (
    RetrievalResult,
)
from document_ingestion.retriever import (
    HybridRetriever,
    RetrievalError,
)


class FakeEmbeddingService:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        self.queries.append(query)

        return np.asarray(
            [0.1, 0.2, 0.3],
            dtype=np.float32,
        )


class FakeSearchStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def hybrid_search(
        self,
        **arguments: object,
    ) -> list[RetrievalResult]:
        self.calls.append(arguments)

        return [
            RetrievalResult(
                chunk_id="chunk-001",
                document_id="document-001",
                document_version="v1",
                chunk_index=0,
                source_name="risk-management.pdf",
                text=(
                    "Residual risks are communicated "
                    "in the instructions for use."
                ),
                contextualized_text=(
                    "Risk Management\n"
                    "Residual risks are communicated "
                    "in the instructions for use."
                ),
                headings=["Risk Management"],
                page_numbers=[12],
                semantic_rank=1,
                lexical_rank=2,
                semantic_similarity=0.91,
                lexical_score=0.42,
                rrf_score=0.0325,
            )
        ]


def create_retriever() -> tuple[
    HybridRetriever,
    FakeEmbeddingService,
    FakeSearchStore,
]:
    embedding_service = FakeEmbeddingService()
    search_store = FakeSearchStore()

    retriever = HybridRetriever(
        embedding_service=embedding_service,
        search_store=search_store,
    )

    return (
        retriever,
        embedding_service,
        search_store,
    )


def test_hybrid_retrieval_preserves_scope() -> None:
    (
        retriever,
        embedding_service,
        search_store,
    ) = create_retriever()

    response = retriever.retrieve(
        "How are residual risks communicated?",
        tenant_id="tenant-001",
        project_id="project-001",
        top_k=5,
        candidate_limit=20,
    )

    assert response.result_count == 1
    assert response.results[0].page_numbers == [12]

    assert embedding_service.queries == [
        "How are residual risks communicated?"
    ]

    call = search_store.calls[0]

    assert call["tenant_id"] == "tenant-001"
    assert call["project_id"] == "project-001"
    assert call["top_k"] == 5
    assert call["candidate_limit"] == 20


def test_query_is_trimmed() -> None:
    retriever, embedding_service, _ = (
        create_retriever()
    )

    response = retriever.retrieve(
        "  IEC 62304 software maintenance  ",
        tenant_id="tenant-001",
        project_id="project-001",
    )

    assert response.query == (
        "IEC 62304 software maintenance"
    )
    assert embedding_service.queries == [
        "IEC 62304 software maintenance"
    ]


def test_rejects_empty_query() -> None:
    retriever, _, _ = create_retriever()

    with pytest.raises(
        RetrievalError,
        match="empty",
    ):
        retriever.retrieve(
            "   ",
            tenant_id="tenant-001",
            project_id="project-001",
        )


def test_candidate_limit_cannot_be_below_top_k() -> None:
    retriever, _, _ = create_retriever()

    with pytest.raises(
        RetrievalError,
        match="candidate_limit",
    ):
        retriever.retrieve(
            "risk controls",
            tenant_id="tenant-001",
            project_id="project-001",
            top_k=10,
            candidate_limit=5,
        )


def test_rejects_cross_path_identifier() -> None:
    retriever, _, _ = create_retriever()

    with pytest.raises(
        Exception,
        match="tenant_id",
    ):
        retriever.retrieve(
            "risk controls",
            tenant_id="../another-tenant",
            project_id="project-001",
        )