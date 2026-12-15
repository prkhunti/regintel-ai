from pathlib import Path

from document_ingestion.models import (
    RetrievalEvaluationCase,
    RetrievalResponse,
    RetrievalResult,
)
from document_ingestion.retrieval_evaluation import (
    RetrievalEvaluator,
    run_retrieval_evaluation,
)


def result(
    chunk_id: str,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id="document-001",
        document_version="v1",
        chunk_index=0,
        source_name="document.pdf",
        text="Relevant text",
        contextualized_text=(
            "Section\nRelevant text"
        ),
        page_numbers=[1],
        rrf_score=0.03,
    )


class FakeRetriever:
    def retrieve(
        self,
        query: str,
        **arguments: object,
    ) -> RetrievalResponse:
        result_mapping = {
            "quality-query": [
                result("irrelevant"),
                result("relevant-001"),
            ],
            "security-query": [],
            "failed-query": [
                result("incorrect"),
            ],
        }

        results = result_mapping[query]

        return RetrievalResponse(
            query=query,
            tenant_id=str(
                arguments["tenant_id"]
            ),
            project_id=str(
                arguments["project_id"]
            ),
            result_count=len(results),
            top_k=int(arguments["top_k"]),
            candidate_limit=int(
                arguments["candidate_limit"]
            ),
            results=results,
        )


def test_calculates_hit_recall_and_mrr() -> None:
    evaluator = RetrievalEvaluator(
        retriever=FakeRetriever(),
        minimum_hit_rate=1.0,
        minimum_mean_recall=1.0,
        minimum_mrr=0.5,
    )

    cases = [
        RetrievalEvaluationCase(
            case_id="quality-001",
            query="quality-query",
            tenant_id="tenant-001",
            project_id="project-001",
            relevant_chunk_ids=[
                "relevant-001"
            ],
        )
    ]

    summary = evaluator.evaluate(
        cases,
        dataset_path="test.jsonl",
    )

    case_result = summary.results[0]

    assert case_result.hit_at_k == 1.0
    assert case_result.recall_at_k == 1.0
    assert case_result.first_relevant_rank == 2
    assert case_result.reciprocal_rank == 0.5
    assert summary.passed is True


def test_security_case_requires_no_results() -> None:
    evaluator = RetrievalEvaluator(
        retriever=FakeRetriever(),
    )

    cases = [
        RetrievalEvaluationCase(
            case_id="security-001",
            query="security-query",
            tenant_id="wrong-tenant",
            project_id="project-001",
            expect_no_results=True,
        )
    ]

    summary = evaluator.evaluate(
        cases,
        dataset_path="test.jsonl",
    )

    assert summary.security_pass_rate == 1.0
    assert summary.results[0].passed is True


def test_failed_retrieval_fails_gate() -> None:
    evaluator = RetrievalEvaluator(
        retriever=FakeRetriever(),
    )

    cases = [
        RetrievalEvaluationCase(
            case_id="quality-failure",
            query="failed-query",
            tenant_id="tenant-001",
            project_id="project-001",
            relevant_chunk_ids=[
                "relevant-001"
            ],
        )
    ]

    summary = evaluator.evaluate(
        cases,
        dataset_path="test.jsonl",
    )

    assert summary.passed is False
    assert summary.hit_rate_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0
    assert summary.failed_case_ids == [
        "quality-failure"
    ]


def test_writes_report(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset.jsonl"
    report = tmp_path / "report.json"

    case = RetrievalEvaluationCase(
        case_id="quality-001",
        query="quality-query",
        tenant_id="tenant-001",
        project_id="project-001",
        relevant_chunk_ids=[
            "relevant-001"
        ],
    )

    dataset.write_text(
        f"{case.model_dump_json()}\n",
        encoding="utf-8",
    )

    summary = run_retrieval_evaluation(
        dataset_path=dataset,
        retriever=FakeRetriever(),
        report_path=report,
        minimum_hit_rate=1.0,
        minimum_mean_recall=1.0,
        minimum_mrr=0.5,
    )

    assert summary.passed is True
    assert report.is_file()
    assert '"case_count": 1' in (
        report.read_text(encoding="utf-8")
    )