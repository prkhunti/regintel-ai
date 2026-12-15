from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from document_ingestion.reranked_retriever import RerankedHybridRetriever
from document_ingestion.reranker import LocalCrossEncoderReranker


class FakeResult(BaseModel):
    chunk_id: str
    contextualized_text: str
    reranker_score: float | None = None
    original_rank: int | None = None


class FakeResponse(BaseModel):
    query: str
    results: list[FakeResult]


class FakeScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.received_pairs: list[tuple[str, str]] = []

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.received_pairs = list(pairs)
        return self.scores


class FakeRetriever:
    def __init__(self, results: list[FakeResult]) -> None:
        self.results = results
        self.received_arguments: dict[str, Any] = {}

    def retrieve(self, **kwargs: Any) -> FakeResponse:
        self.received_arguments = kwargs
        return FakeResponse(
            query=kwargs["query"],
            results=self.results[: kwargs["top_k"]],
        )


def make_results() -> list[FakeResult]:
    return [
        FakeResult(
            chunk_id="chunk-001",
            contextualized_text="General device information.",
        ),
        FakeResult(
            chunk_id="chunk-002",
            contextualized_text="Residual risks must be communicated to users.",
        ),
        FakeResult(
            chunk_id="chunk-003",
            contextualized_text="Software maintenance planning information.",
        ),
    ]


def test_reranker_orders_candidates_by_cross_encoder_score() -> None:
    scorer = FakeScorer([0.2, 4.8, -1.0])
    reranker = LocalCrossEncoderReranker(scorer)

    results = reranker.rerank(
        query="How are residual risks communicated?",
        results=make_results(),
        top_k=2,
    )

    assert [result.chunk_id for result in results] == [
        "chunk-002",
        "chunk-001",
    ]
    assert results[0].reranker_score == pytest.approx(4.8)
    assert results[0].original_rank == 2

    assert scorer.received_pairs == [
        (
            "How are residual risks communicated?",
            "General device information.",
        ),
        (
            "How are residual risks communicated?",
            "Residual risks must be communicated to users.",
        ),
        (
            "How are residual risks communicated?",
            "Software maintenance planning information.",
        ),
    ]


def test_reranker_uses_original_rank_as_tie_breaker() -> None:
    scorer = FakeScorer([1.0, 1.0, 0.5])
    reranker = LocalCrossEncoderReranker(scorer)

    results = reranker.rerank(
        query="risk communication",
        results=make_results(),
        top_k=3,
    )

    assert [result.chunk_id for result in results] == [
        "chunk-001",
        "chunk-002",
        "chunk-003",
    ]


def test_reranker_rejects_wrong_number_of_scores() -> None:
    scorer = FakeScorer([1.0])
    reranker = LocalCrossEncoderReranker(scorer)

    with pytest.raises(ValueError, match="different number of scores"):
        reranker.rerank(
            query="risk communication",
            results=make_results(),
            top_k=2,
        )


def test_reranker_rejects_empty_query() -> None:
    reranker = LocalCrossEncoderReranker(FakeScorer([]))

    with pytest.raises(ValueError, match="query must not be empty"):
        reranker.rerank(
            query=" ",
            results=make_results(),
            top_k=2,
        )


def test_reranked_retriever_fetches_larger_candidate_pool() -> None:
    base_retriever = FakeRetriever(make_results())
    reranker = LocalCrossEncoderReranker(FakeScorer([0.1, 5.0, 0.3]))
    retriever = RerankedHybridRetriever(
        base_retriever=base_retriever,  # type: ignore[arg-type]
        reranker=reranker,
    )

    response = retriever.retrieve(
        query="How are residual risks communicated?",
        tenant_id="tenant-a",
        project_id="project-a",
        top_k=2,
        rerank_candidate_count=3,
        retrieval_candidate_limit=10,
    )

    assert [result.chunk_id for result in response.results] == [
        "chunk-002",
        "chunk-003",
    ]
    assert base_retriever.received_arguments["tenant_id"] == "tenant-a"
    assert base_retriever.received_arguments["project_id"] == "project-a"
    assert base_retriever.received_arguments["top_k"] == 3
    assert base_retriever.received_arguments["candidate_limit"] == 10


def test_candidate_pool_must_cover_top_k() -> None:
    retriever = RerankedHybridRetriever(
        base_retriever=FakeRetriever(make_results()),  # type: ignore[arg-type]
        reranker=LocalCrossEncoderReranker(FakeScorer([])),
    )

    with pytest.raises(
        ValueError,
        match="rerank_candidate_count must be",
    ):
        retriever.retrieve(
            query="test",
            tenant_id="tenant-a",
            project_id="project-a",
            top_k=10,
            rerank_candidate_count=5,
        )
