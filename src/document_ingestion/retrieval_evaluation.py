import math
import statistics
import time
from pathlib import Path
from typing import Any

from document_ingestion.manifest import (
    atomic_write_text,
)
from document_ingestion.models import (
    RetrievalCaseResult,
    RetrievalEvaluationCase,
    RetrievalEvaluationSummary,
)
from document_ingestion.retrieval_dataset import (
    load_retrieval_dataset,
)


def percentile(
    values: list[float],
    percentile_value: float,
) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(
            percentile_value * len(ordered)
        ) - 1,
    )

    return ordered[index]


class RetrievalEvaluator:
    def __init__(
        self,
        *,
        retriever: Any,
        minimum_hit_rate: float = 0.80,
        minimum_mean_recall: float = 0.80,
        minimum_mrr: float = 0.70,
        minimum_security_pass_rate: float = 1.0,
        maximum_p95_latency_ms: float | None = None,
    ) -> None:
        self.retriever = retriever
        self.minimum_hit_rate = minimum_hit_rate
        self.minimum_mean_recall = (
            minimum_mean_recall
        )
        self.minimum_mrr = minimum_mrr
        self.minimum_security_pass_rate = (
            minimum_security_pass_rate
        )
        self.maximum_p95_latency_ms = (
            maximum_p95_latency_ms
        )

    def evaluate_case(
        self,
        case: RetrievalEvaluationCase,
    ) -> RetrievalCaseResult:
        started_at = time.perf_counter()

        response = self.retriever.retrieve(
            case.query,
            tenant_id=case.tenant_id,
            project_id=case.project_id,
            top_k=case.top_k,
            candidate_limit=case.candidate_limit,
        )

        latency_ms = round(
            (time.perf_counter() - started_at)
            * 1000,
            3,
        )

        retrieved_ids = [
            result.chunk_id
            for result in response.results
        ]

        if case.expect_no_results:
            passed = not retrieved_ids

            return RetrievalCaseResult(
                case_id=case.case_id,
                query=case.query,
                tags=case.tags,
                retrieved_chunk_ids=(
                    retrieved_ids
                ),
                relevant_retrieved_ids=[],
                latency_ms=latency_ms,
                passed=passed,
                failure_reason=(
                    None
                    if passed
                    else (
                        "Unauthorized scope returned "
                        "one or more chunks."
                    )
                ),
            )

        relevant_ids = set(
            case.relevant_chunk_ids
        )

        relevant_retrieved_ids = [
            chunk_id
            for chunk_id in retrieved_ids
            if chunk_id in relevant_ids
        ]

        hit_at_k = float(
            bool(relevant_retrieved_ids)
        )

        recall_at_k = (
            len(set(relevant_retrieved_ids))
            / len(relevant_ids)
        )

        first_relevant_rank: int | None = None

        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1,
        ):
            if chunk_id in relevant_ids:
                first_relevant_rank = rank
                break

        reciprocal_rank = (
            1.0 / first_relevant_rank
            if first_relevant_rank
            else 0.0
        )

        passed = (
            recall_at_k >= case.minimum_recall
        )

        return RetrievalCaseResult(
            case_id=case.case_id,
            query=case.query,
            tags=case.tags,
            retrieved_chunk_ids=retrieved_ids,
            relevant_retrieved_ids=(
                relevant_retrieved_ids
            ),
            hit_at_k=round(hit_at_k, 4),
            recall_at_k=round(
                recall_at_k,
                4,
            ),
            reciprocal_rank=round(
                reciprocal_rank,
                4,
            ),
            first_relevant_rank=(
                first_relevant_rank
            ),
            latency_ms=latency_ms,
            passed=passed,
            failure_reason=(
                None
                if passed
                else (
                    "Recall did not meet the "
                    f"case threshold of "
                    f"{case.minimum_recall:.2f}."
                )
            ),
        )

    def evaluate(
        self,
        cases: list[RetrievalEvaluationCase],
        *,
        dataset_path: str,
    ) -> RetrievalEvaluationSummary:
        results = [
            self.evaluate_case(case)
            for case in cases
        ]

        quality_results = [
            result
            for case, result in zip(
                cases,
                results,
                strict=True,
            )
            if not case.expect_no_results
        ]

        security_results = [
            result
            for case, result in zip(
                cases,
                results,
                strict=True,
            )
            if case.expect_no_results
        ]

        hit_rate = (
            statistics.fmean(
                result.hit_at_k or 0.0
                for result in quality_results
            )
            if quality_results
            else 0.0
        )

        mean_recall = (
            statistics.fmean(
                result.recall_at_k or 0.0
                for result in quality_results
            )
            if quality_results
            else 0.0
        )

        mrr = (
            statistics.fmean(
                result.reciprocal_rank or 0.0
                for result in quality_results
            )
            if quality_results
            else 0.0
        )

        security_pass_rate = (
            statistics.fmean(
                float(result.passed)
                for result in security_results
            )
            if security_results
            else 1.0
        )

        latencies = [
            result.latency_ms
            for result in results
        ]

        median_latency = statistics.median(
            latencies
        )
        p95_latency = percentile(
            latencies,
            0.95,
        )

        aggregate_passed = all(
            [
                bool(quality_results),
                hit_rate >= self.minimum_hit_rate,
                (
                    mean_recall
                    >= self.minimum_mean_recall
                ),
                mrr >= self.minimum_mrr,
                (
                    security_pass_rate
                    >= self.minimum_security_pass_rate
                ),
                (
                    self.maximum_p95_latency_ms
                    is None
                    or p95_latency
                    <= self.maximum_p95_latency_ms
                ),
                all(
                    result.passed
                    for result in results
                ),
            ]
        )

        return RetrievalEvaluationSummary(
            dataset_path=dataset_path,
            case_count=len(results),
            quality_case_count=len(
                quality_results
            ),
            security_case_count=len(
                security_results
            ),
            hit_rate_at_k=round(
                hit_rate,
                4,
            ),
            mean_recall_at_k=round(
                mean_recall,
                4,
            ),
            mean_reciprocal_rank=round(
                mrr,
                4,
            ),
            security_pass_rate=round(
                security_pass_rate,
                4,
            ),
            median_latency_ms=round(
                median_latency,
                3,
            ),
            p95_latency_ms=round(
                p95_latency,
                3,
            ),
            passed=aggregate_passed,
            failed_case_ids=[
                result.case_id
                for result in results
                if not result.passed
            ],
            results=results,
        )


def run_retrieval_evaluation(
    *,
    dataset_path: Path,
    retriever: Any,
    report_path: Path,
    minimum_hit_rate: float = 0.80,
    minimum_mean_recall: float = 0.80,
    minimum_mrr: float = 0.70,
    minimum_security_pass_rate: float = 1.0,
    maximum_p95_latency_ms: float | None = None,
) -> RetrievalEvaluationSummary:
    cases = load_retrieval_dataset(
        dataset_path
    )

    evaluator = RetrievalEvaluator(
        retriever=retriever,
        minimum_hit_rate=minimum_hit_rate,
        minimum_mean_recall=(
            minimum_mean_recall
        ),
        minimum_mrr=minimum_mrr,
        minimum_security_pass_rate=(
            minimum_security_pass_rate
        ),
        maximum_p95_latency_ms=(
            maximum_p95_latency_ms
        ),
    )

    summary = evaluator.evaluate(
        cases,
        dataset_path=str(dataset_path),
    )

    atomic_write_text(
        report_path,
        summary.model_dump_json(indent=2),
    )

    return summary