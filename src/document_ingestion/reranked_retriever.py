from __future__ import annotations

from typing import Any

from document_ingestion.models import RetrievalResponse
from document_ingestion.reranker import LocalCrossEncoderReranker
from document_ingestion.retriever import HybridRetriever


class RerankedHybridRetriever:
    def __init__(
        self,
        *,
        base_retriever: HybridRetriever,
        reranker: LocalCrossEncoderReranker,
    ) -> None:
        self.base_retriever = base_retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        project_id: str,
        top_k: int = 10,
        rerank_candidate_count: int = 20,
        retrieval_candidate_limit: int = 50,
        **kwargs: Any,
    ) -> RetrievalResponse:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if rerank_candidate_count < top_k:
            raise ValueError("rerank_candidate_count must be greater than or equal to top_k.")

        if retrieval_candidate_limit < rerank_candidate_count:
            raise ValueError(
                "retrieval_candidate_limit must be greater than or equal to rerank_candidate_count."
            )

        response = self.base_retriever.retrieve(
            query=query,
            tenant_id=tenant_id,
            project_id=project_id,
            top_k=rerank_candidate_count,
            candidate_limit=retrieval_candidate_limit,
            **kwargs,
        )

        reranked_results = self.reranker.rerank(
            query=query,
            results=response.results,
            top_k=top_k,
        )

        return response.model_copy(update={"results": reranked_results})
