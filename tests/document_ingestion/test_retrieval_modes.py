import numpy as np

from document_ingestion.models import (
    RetrievalResult,
)
from document_ingestion.retriever import (
    HybridRetriever,
    RetrievalMode,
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


class FakeMultiModeStore:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def make_result(
        self,
    ) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                chunk_id="chunk-001",
                document_id="document-001",
                document_version="v1",
                chunk_index=0,
                source_name="document.pdf",
                text="Evidence",
                contextualized_text=(
                    "Section\nEvidence"
                ),
                rrf_score=0.01,
            )
        ]

    def semantic_search(
        self,
        **arguments: object,
    ) -> list[RetrievalResult]:
        self.calls.append("semantic")
        return self.make_result()

    def lexical_search(
        self,
        **arguments: object,
    ) -> list[RetrievalResult]:
        self.calls.append("lexical")
        return self.make_result()

    def hybrid_search(
        self,
        **arguments: object,
    ) -> list[RetrievalResult]:
        self.calls.append("hybrid")
        return self.make_result()


def test_semantic_mode_generates_embedding() -> None:
    embeddings = FakeEmbeddingService()
    store = FakeMultiModeStore()

    retriever = HybridRetriever(
        embedding_service=embeddings,
        search_store=store,
    )

    retriever.retrieve(
        "residual risk",
        tenant_id="tenant-001",
        project_id="project-001",
        mode=RetrievalMode.SEMANTIC,
    )

    assert store.calls == ["semantic"]
    assert embeddings.queries == [
        "residual risk"
    ]


def test_lexical_mode_skips_embedding() -> None:
    embeddings = FakeEmbeddingService()
    store = FakeMultiModeStore()

    retriever = HybridRetriever(
        embedding_service=embeddings,
        search_store=store,
    )

    retriever.retrieve(
        "IEC 62304",
        tenant_id="tenant-001",
        project_id="project-001",
        mode=RetrievalMode.LEXICAL,
    )

    assert store.calls == ["lexical"]
    assert embeddings.queries == []


def test_default_mode_is_hybrid() -> None:
    embeddings = FakeEmbeddingService()
    store = FakeMultiModeStore()

    retriever = HybridRetriever(
        embedding_service=embeddings,
        search_store=store,
    )

    retriever.retrieve(
        "software maintenance requirements",
        tenant_id="tenant-001",
        project_id="project-001",
    )

    assert store.calls == ["hybrid"]
    assert embeddings.queries == [
        "software maintenance requirements"
    ]