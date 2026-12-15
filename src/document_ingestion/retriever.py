from enum import StrEnum
from typing import Any

from document_ingestion.converter import (
    validate_identifier,
)
from document_ingestion.models import (
    RetrievalResponse,
)


DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_LIMIT = 20
DEFAULT_RRF_K = 60


class RetrievalMode(StrEnum):
    SEMANTIC = "semantic"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


class RetrievalError(RuntimeError):
    """Raised when a retrieval request is invalid."""


class HybridRetriever:
    def __init__(
        self,
        *,
        embedding_service: Any,
        search_store: Any,
    ) -> None:
        self.embedding_service = embedding_service
        self.search_store = search_store

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        project_id: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_limit: int = (
            DEFAULT_CANDIDATE_LIMIT
        ),
        rrf_k: int = DEFAULT_RRF_K,
        mode: RetrievalMode | str = (
            RetrievalMode.HYBRID
        ),
    ) -> RetrievalResponse:
        query = query.strip()

        if not query:
            raise RetrievalError(
                "The retrieval query is empty."
            )

        if len(query) > 2_000:
            raise RetrievalError(
                "The retrieval query exceeds "
                "2,000 characters."
            )

        tenant_id = validate_identifier(
            "tenant_id",
            tenant_id,
        )
        project_id = validate_identifier(
            "project_id",
            project_id,
        )

        if not 1 <= top_k <= 50:
            raise RetrievalError(
                "top_k must be between 1 and 50."
            )

        if not top_k <= candidate_limit <= 200:
            raise RetrievalError(
                "candidate_limit must be between "
                "top_k and 200."
            )

        if rrf_k <= 0:
            raise RetrievalError(
                "rrf_k must be greater than zero."
            )

        try:
            mode = RetrievalMode(mode)
        except ValueError as error:
            raise RetrievalError(
                f"Unsupported retrieval mode: {mode}"
            ) from error

        if mode == RetrievalMode.LEXICAL:
            results = (
                self.search_store.lexical_search(
                    query=query,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    top_k=top_k,
                    candidate_limit=(
                        candidate_limit
                    ),
                    rrf_k=rrf_k,
                )
            )
        else:
            query_embedding = (
                self.embedding_service.embed_query(
                    query
                )
            )

            if mode == RetrievalMode.SEMANTIC:
                results = (
                    self.search_store
                    .semantic_search(
                        query_embedding=(
                            query_embedding
                        ),
                        tenant_id=tenant_id,
                        project_id=project_id,
                        top_k=top_k,
                        candidate_limit=(
                            candidate_limit
                        ),
                        rrf_k=rrf_k,
                    )
                )
            else:
                results = (
                    self.search_store
                    .hybrid_search(
                        query=query,
                        query_embedding=(
                            query_embedding
                        ),
                        tenant_id=tenant_id,
                        project_id=project_id,
                        top_k=top_k,
                        candidate_limit=(
                            candidate_limit
                        ),
                        rrf_k=rrf_k,
                    )
                )

        return RetrievalResponse(
            query=query,
            tenant_id=tenant_id,
            project_id=project_id,
            result_count=len(results),
            top_k=top_k,
            candidate_limit=candidate_limit,
            results=results,
        )