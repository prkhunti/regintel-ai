from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from document_ingestion.reranking_ablation import (
    AblationCase,
    AblationConfiguration,
    RerankingAblationRunner,
    TimedPairScorer,
    load_ablation_cases,
    write_ablation_report,
)


class FakeResult:
    def __init__(self, chunk_id: str) -> None:
        self.chunk_id = chunk_id


class FakeResponse:
    def __init__(self, chunk_ids: list[str]) -> None:
        self.results = [
            FakeResult(chunk_id)
            for chunk_id in chunk_ids
        ]


class FakeScorer:
    def score(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        return [float(index) for index, _ in enumerate(pairs)]


class FakeHybridRetriever:
    def retrieve(self, **kwargs: Any) -> FakeResponse:
        query = kwargs["query"]

        if query == "isolation query":
            return FakeResponse([])

        if query == "risk query":
            return FakeResponse(["irrelevant", "risk-chunk"])

        return FakeResponse(["software-chunk", "irrelevant"])


class FakeRerankedRetriever:
    def __init__(self, timed_scorer: TimedPairScorer) -> None:
        self._timed_scorer = timed_scorer

    def retrieve(self, **kwargs: Any) -> FakeResponse:
        query = kwargs["query"]

        # Simulate one cross-encoder call so timing is recorded.
        self._timed_scorer.score(
            [(query, "candidate one"), (query, "candidate two")]
        )

        if query == "isolation query":
            return FakeResponse([])

        if query == "risk query":
            return FakeResponse(["risk-chunk", "irrelevant"])

        return FakeResponse(["software-chunk", "irrelevant"])


def make_cases() -> list[AblationCase]:
    return [
        AblationCase(
            case_id="risk",
            query="risk query",
            tenant_id="tenant-a",
            project_id="project-a",
            relevant_chunk_ids=["risk-chunk"],
        ),
        AblationCase(
            case_id="software",
            query="software query",
            tenant_id="tenant-a",
            project_id="project-a",
            relevant_chunk_ids=["software-chunk"],
        ),
        AblationCase(
            case_id="isolation",
            query="isolation query",
            tenant_id="tenant-with-no-access",
            project_id="project-a",
            relevant_chunk_ids=[],
            expected_no_results=True,
        ),
    ]


def test_ablation_accepts_quality_improvement() -> None:
    timed_scorer = TimedPairScorer(FakeScorer())

    runner = RerankingAblationRunner(
        hybrid_retriever=FakeHybridRetriever(),
        reranked_retriever=FakeRerankedRetriever(
            timed_scorer
        ),
        timed_reranker_scorer=timed_scorer,
        configuration=AblationConfiguration(
            top_k=2,
            rerank_candidate_count=2,
            retrieval_candidate_limit=4,
            minimum_mrr_gain=0.20,
            maximum_p95_latency_increase_ms=500,
        ),
    )

    report = runner.run(make_cases())

    assert report.hybrid.mrr == pytest.approx(0.75)
    assert report.hybrid_reranked.mrr == pytest.approx(1.0)
    assert report.decision.mrr_delta == pytest.approx(0.25)
    assert report.decision.queries_improved == 1
    assert report.decision.queries_unchanged == 1
    assert report.decision.queries_degraded == 0
    assert report.hybrid_reranked.isolation_pass_rate == 1.0
    assert report.decision.accepted is True
    assert report.reranker_median_latency_ms >= 0


def test_loader_accepts_legacy_field_names(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "case_id": "legacy-case",
                "query": "test query",
                "tenant_id": "tenant-a",
                "project_id": "project-a",
                "expected_chunk_ids": ["chunk-001"],
                "expect_no_results": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_ablation_cases(dataset)

    assert len(cases) == 1
    assert cases[0].relevant_chunk_ids == ["chunk-001"]
    assert cases[0].expected_no_results is False


def test_report_is_written_as_json(
    tmp_path: Path,
) -> None:
    timed_scorer = TimedPairScorer(FakeScorer())

    runner = RerankingAblationRunner(
        hybrid_retriever=FakeHybridRetriever(),
        reranked_retriever=FakeRerankedRetriever(
            timed_scorer
        ),
        timed_reranker_scorer=timed_scorer,
        configuration=AblationConfiguration(
            top_k=2,
            rerank_candidate_count=2,
            retrieval_candidate_limit=4,
            minimum_mrr_gain=0,
        ),
    )

    report = runner.run(make_cases())
    output = tmp_path / "report.json"

    write_ablation_report(report, output)

    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["hybrid"]["strategy"] == "hybrid"
    assert (
        payload["hybrid_reranked"]["strategy"]
        == "hybrid_reranked"
    )
    assert "decision" in payload


def test_configuration_rejects_small_candidate_pool() -> None:
    with pytest.raises(
        ValueError,
        match="rerank_candidate_count",
    ):
        AblationConfiguration(
            top_k=5,
            rerank_candidate_count=4,
        )