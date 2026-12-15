from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from document_ingestion.reranker import PairScorer


class Retriever(Protocol):
    def retrieve(self, **kwargs: Any) -> Any:
        ...


class AblationCase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    case_id: str
    query: str
    tenant_id: str
    project_id: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    expected_no_results: bool = False


class StrategyCaseResult(BaseModel):
    case_id: str
    query: str
    retrieved_chunk_ids: list[str]
    relevant_chunk_ids: list[str]
    hit_at_k: float | None
    recall_at_k: float | None
    reciprocal_rank: float | None
    latency_ms: float
    expected_no_results: bool
    isolation_passed: bool | None


class StrategySummary(BaseModel):
    strategy: str
    evaluated_cases: int
    quality_cases: int
    isolation_cases: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    median_latency_ms: float
    p95_latency_ms: float
    isolation_pass_rate: float
    cases: list[StrategyCaseResult]


class AblationDecision(BaseModel):
    mrr_delta: float
    recall_at_k_delta: float
    p95_latency_delta_ms: float
    queries_improved: int
    queries_unchanged: int
    queries_degraded: int
    minimum_mrr_gain: float
    maximum_p95_latency_increase_ms: float
    accepted: bool
    reasons: list[str]


class RerankingAblationReport(BaseModel):
    top_k: int
    rerank_candidate_count: int
    retrieval_candidate_limit: int
    hybrid: StrategySummary
    hybrid_reranked: StrategySummary
    reranker_median_latency_ms: float
    reranker_p95_latency_ms: float
    decision: AblationDecision


@dataclass(frozen=True)
class AblationConfiguration:
    top_k: int = 5
    rerank_candidate_count: int = 20
    retrieval_candidate_limit: int = 80
    rrf_k: int = 60
    minimum_mrr_gain: float = 0.03
    maximum_p95_latency_increase_ms: float = 500.0

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")

        if self.rerank_candidate_count < self.top_k:
            raise ValueError(
                "rerank_candidate_count must be greater than or equal to top_k"
            )

        if self.retrieval_candidate_limit < self.rerank_candidate_count:
            raise ValueError(
                "retrieval_candidate_limit must be greater than or equal to "
                "rerank_candidate_count"
            )

        if self.minimum_mrr_gain < 0:
            raise ValueError("minimum_mrr_gain must not be negative")

        if self.maximum_p95_latency_increase_ms < 0:
            raise ValueError(
                "maximum_p95_latency_increase_ms must not be negative"
            )


class TimedPairScorer:
    """Records cross-encoder inference time separately from total retrieval."""

    def __init__(self, delegate: PairScorer) -> None:
        self._delegate = delegate
        self._latencies_ms: list[float] = []

    @property
    def latencies_ms(self) -> list[float]:
        return list(self._latencies_ms)

    def reset(self) -> None:
        self._latencies_ms.clear()

    def score(
        self,
        pairs: Sequence[tuple[str, str]],
    ) -> list[float]:
        started = perf_counter()

        try:
            return self._delegate.score(pairs)
        finally:
            elapsed_ms = (perf_counter() - started) * 1000
            self._latencies_ms.append(elapsed_ms)


def load_ablation_cases(dataset_path: Path) -> list[AblationCase]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    cases: list[AblationCase] = []

    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            stripped = line.strip()

            if not stripped:
                continue

            try:
                raw_case = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            # Accept either spelling if an earlier dataset used
            # expect_no_results.
            if (
                "expect_no_results" in raw_case
                and "expected_no_results" not in raw_case
            ):
                raw_case["expected_no_results"] = raw_case[
                    "expect_no_results"
                ]

            # Accept expected_chunk_ids as a backwards-compatible name.
            if (
                "expected_chunk_ids" in raw_case
                and "relevant_chunk_ids" not in raw_case
            ):
                raw_case["relevant_chunk_ids"] = raw_case[
                    "expected_chunk_ids"
                ]

            cases.append(AblationCase.model_validate(raw_case))

    if not cases:
        raise ValueError("The ablation dataset contains no cases")

    identifiers = [case.case_id for case in cases]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("The ablation dataset contains duplicate case IDs")

    return cases


class RerankingAblationRunner:
    def __init__(
        self,
        *,
        hybrid_retriever: Retriever,
        reranked_retriever: Retriever,
        timed_reranker_scorer: TimedPairScorer,
        configuration: AblationConfiguration | None = None,
    ) -> None:
        self._hybrid_retriever = hybrid_retriever
        self._reranked_retriever = reranked_retriever
        self._timed_reranker_scorer = timed_reranker_scorer
        self._configuration = configuration or AblationConfiguration()

    def run(
        self,
        cases: Sequence[AblationCase],
    ) -> RerankingAblationReport:
        if not cases:
            raise ValueError("At least one evaluation case is required")

        self._warm_reranker(cases[0])
        self._timed_reranker_scorer.reset()

        hybrid = self._evaluate_strategy(
            strategy="hybrid",
            cases=cases,
            retrieve=self._retrieve_hybrid,
        )

        hybrid_reranked = self._evaluate_strategy(
            strategy="hybrid_reranked",
            cases=cases,
            retrieve=self._retrieve_reranked,
        )

        reranker_latencies = self._timed_reranker_scorer.latencies_ms

        decision = self._make_decision(
            hybrid=hybrid,
            hybrid_reranked=hybrid_reranked,
        )

        return RerankingAblationReport(
            top_k=self._configuration.top_k,
            rerank_candidate_count=(
                self._configuration.rerank_candidate_count
            ),
            retrieval_candidate_limit=(
                self._configuration.retrieval_candidate_limit
            ),
            hybrid=hybrid,
            hybrid_reranked=hybrid_reranked,
            reranker_median_latency_ms=_median_or_zero(
                reranker_latencies
            ),
            reranker_p95_latency_ms=_percentile_95(
                reranker_latencies
            ),
            decision=decision,
        )

    def _warm_reranker(self, case: AblationCase) -> None:
        """Exclude model loading and first inference from warm latency."""

        self._retrieve_reranked(case)

    def _retrieve_hybrid(self, case: AblationCase) -> Any:
        return self._hybrid_retriever.retrieve(
            query=case.query,
            tenant_id=case.tenant_id,
            project_id=case.project_id,
            top_k=self._configuration.top_k,
            candidate_limit=(
                self._configuration.retrieval_candidate_limit
            ),
            rrf_k=self._configuration.rrf_k,
        )

    def _retrieve_reranked(self, case: AblationCase) -> Any:
        return self._reranked_retriever.retrieve(
            query=case.query,
            tenant_id=case.tenant_id,
            project_id=case.project_id,
            top_k=self._configuration.top_k,
            rerank_candidate_count=(
                self._configuration.rerank_candidate_count
            ),
            retrieval_candidate_limit=(
                self._configuration.retrieval_candidate_limit
            ),
            rrf_k=self._configuration.rrf_k,
        )

    def _evaluate_strategy(
        self,
        *,
        strategy: str,
        cases: Sequence[AblationCase],
        retrieve: Callable[[AblationCase], Any],
    ) -> StrategySummary:
        results: list[StrategyCaseResult] = []

        for case in cases:
            started = perf_counter()
            response = retrieve(case)
            latency_ms = (perf_counter() - started) * 1000

            retrieved_chunk_ids = _extract_chunk_ids(response)
            results.append(
                _evaluate_case(
                    case=case,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    latency_ms=latency_ms,
                )
            )

        quality_cases = [
            result
            for result in results
            if result.relevant_chunk_ids
        ]
        isolation_cases = [
            result
            for result in results
            if result.expected_no_results
        ]

        return StrategySummary(
            strategy=strategy,
            evaluated_cases=len(results),
            quality_cases=len(quality_cases),
            isolation_cases=len(isolation_cases),
            hit_rate_at_k=_average(
                [
                    float(result.hit_at_k)
                    for result in quality_cases
                    if result.hit_at_k is not None
                ]
            ),
            recall_at_k=_average(
                [
                    float(result.recall_at_k)
                    for result in quality_cases
                    if result.recall_at_k is not None
                ]
            ),
            mrr=_average(
                [
                    float(result.reciprocal_rank)
                    for result in quality_cases
                    if result.reciprocal_rank is not None
                ]
            ),
            median_latency_ms=_median_or_zero(
                [result.latency_ms for result in results]
            ),
            p95_latency_ms=_percentile_95(
                [result.latency_ms for result in results]
            ),
            isolation_pass_rate=_average(
                [
                    1.0 if result.isolation_passed else 0.0
                    for result in isolation_cases
                ],
                empty_value=1.0,
            ),
            cases=results,
        )

    def _make_decision(
        self,
        *,
        hybrid: StrategySummary,
        hybrid_reranked: StrategySummary,
    ) -> AblationDecision:
        mrr_delta = hybrid_reranked.mrr - hybrid.mrr
        recall_delta = (
            hybrid_reranked.recall_at_k - hybrid.recall_at_k
        )
        p95_delta = (
            hybrid_reranked.p95_latency_ms - hybrid.p95_latency_ms
        )

        hybrid_by_id = {
            result.case_id: result
            for result in hybrid.cases
            if result.relevant_chunk_ids
        }
        reranked_by_id = {
            result.case_id: result
            for result in hybrid_reranked.cases
            if result.relevant_chunk_ids
        }

        improved = 0
        unchanged = 0
        degraded = 0

        for case_id, baseline in hybrid_by_id.items():
            candidate = reranked_by_id[case_id]

            baseline_score = (
                float(baseline.reciprocal_rank or 0),
                float(baseline.recall_at_k or 0),
            )
            candidate_score = (
                float(candidate.reciprocal_rank or 0),
                float(candidate.recall_at_k or 0),
            )

            if candidate_score > baseline_score:
                improved += 1
            elif candidate_score < baseline_score:
                degraded += 1
            else:
                unchanged += 1

        reasons: list[str] = []

        if mrr_delta < self._configuration.minimum_mrr_gain:
            reasons.append(
                "MRR improvement did not meet the configured threshold"
            )

        if recall_delta < 0:
            reasons.append("Recall@K decreased after reranking")

        if p95_delta > (
            self._configuration.maximum_p95_latency_increase_ms
        ):
            reasons.append(
                "p95 latency increase exceeded the configured threshold"
            )

        if hybrid_reranked.isolation_pass_rate < 1.0:
            reasons.append("One or more isolation cases failed")

        return AblationDecision(
            mrr_delta=mrr_delta,
            recall_at_k_delta=recall_delta,
            p95_latency_delta_ms=p95_delta,
            queries_improved=improved,
            queries_unchanged=unchanged,
            queries_degraded=degraded,
            minimum_mrr_gain=(
                self._configuration.minimum_mrr_gain
            ),
            maximum_p95_latency_increase_ms=(
                self._configuration.maximum_p95_latency_increase_ms
            ),
            accepted=not reasons,
            reasons=reasons,
        )


def write_ablation_report(
    report: RerankingAblationReport,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        f"{output_path.suffix}.tmp"
    )
    temporary_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)


def _extract_chunk_ids(response: Any) -> list[str]:
    results = getattr(response, "results", None)

    if results is None and isinstance(response, dict):
        results = response.get("results")

    if results is None:
        raise ValueError("Retriever response does not contain results")

    chunk_ids: list[str] = []

    for result in results:
        if isinstance(result, dict):
            chunk_id = result.get("chunk_id")
        else:
            chunk_id = getattr(result, "chunk_id", None)

        if not chunk_id:
            raise ValueError("Retrieval result does not contain chunk_id")

        chunk_ids.append(str(chunk_id))

    return chunk_ids


def _evaluate_case(
    *,
    case: AblationCase,
    retrieved_chunk_ids: list[str],
    latency_ms: float,
) -> StrategyCaseResult:
    relevant = set(case.relevant_chunk_ids)

    if relevant:
        retrieved_relevant = [
            chunk_id
            for chunk_id in retrieved_chunk_ids
            if chunk_id in relevant
        ]

        hit_at_k: float | None = (
            1.0 if retrieved_relevant else 0.0
        )
        recall_at_k: float | None = (
            len(set(retrieved_relevant)) / len(relevant)
        )

        reciprocal_rank: float | None = 0.0

        for rank, chunk_id in enumerate(
            retrieved_chunk_ids,
            start=1,
        ):
            if chunk_id in relevant:
                reciprocal_rank = 1.0 / rank
                break
    else:
        hit_at_k = None
        recall_at_k = None
        reciprocal_rank = None

    isolation_passed = (
        not retrieved_chunk_ids
        if case.expected_no_results
        else None
    )

    return StrategyCaseResult(
        case_id=case.case_id,
        query=case.query,
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=case.relevant_chunk_ids,
        hit_at_k=hit_at_k,
        recall_at_k=recall_at_k,
        reciprocal_rank=reciprocal_rank,
        latency_ms=latency_ms,
        expected_no_results=case.expected_no_results,
        isolation_passed=isolation_passed,
    )


def _average(
    values: Sequence[float],
    *,
    empty_value: float = 0.0,
) -> float:
    if not values:
        return empty_value

    return sum(values) / len(values)


def _median_or_zero(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    return float(median(values))


def _percentile_95(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(0, ceil(0.95 * len(ordered)) - 1)
    return float(ordered[index])