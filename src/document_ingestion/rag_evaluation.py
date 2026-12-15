from __future__ import annotations

import json
from collections.abc import Sequence
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from document_ingestion.answer_generator import (
    GroundedAnswerGenerator,
)
from document_ingestion.answer_models import (
    AnswerMode,
    AnswerStatus,
    ClaimKind,
    GroundedAnswer,
)


class Retriever(Protocol):
    def retrieve(self, **kwargs: Any) -> Any:
        ...


class FaithfulnessScorer(Protocol):
    def score(
        self,
        *,
        question: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> float:
        ...


class RagEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    question: str
    mode: AnswerMode
    tenant_id: str
    project_id: str
    expected_status: AnswerStatus
    expected_cited_chunk_ids: list[str] = Field(
        default_factory=list
    )
    expected_answer_phrases: list[str] = Field(
        default_factory=list
    )
    forbidden_answer_phrases: list[str] = Field(
        default_factory=list
    )
    expect_no_evidence: bool = False


class RagCaseResult(BaseModel):
    case_id: str
    mode: AnswerMode
    expected_status: AnswerStatus
    actual_status: AnswerStatus
    retrieved_chunk_ids: list[str]
    cited_chunk_ids: list[str]
    answer_text: str
    status_correct: bool
    citation_validity: float
    citation_completeness: float
    expected_citation_recall: float
    mode_compliance: float
    expected_phrase_score: float
    forbidden_phrase_score: float
    refusal_correct: bool | None
    isolation_passed: bool | None
    faithfulness: float | None
    latency_ms: float
    failures: list[str]


class RagEvaluationThresholds(BaseModel):
    minimum_status_accuracy: float = 1.0
    minimum_citation_validity: float = 1.0
    minimum_citation_completeness: float = 1.0
    minimum_expected_citation_recall: float = 0.90
    minimum_mode_compliance: float = 1.0
    minimum_refusal_accuracy: float = 1.0
    minimum_isolation_pass_rate: float = 1.0
    minimum_faithfulness: float = 0.85
    maximum_p95_latency_ms: float = 30_000.0


class RagEvaluationSummary(BaseModel):
    case_count: int
    status_accuracy: float
    citation_validity: float
    citation_completeness: float
    expected_citation_recall: float
    mode_compliance: float
    expected_phrase_score: float
    forbidden_phrase_score: float
    refusal_accuracy: float
    isolation_pass_rate: float
    average_faithfulness: float
    median_latency_ms: float
    p95_latency_ms: float
    accepted: bool
    gate_failures: list[str]
    cases: list[RagCaseResult]


def load_rag_evaluation_cases(
    dataset_path: Path,
) -> list[RagEvaluationCase]:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset does not exist: {dataset_path}"
        )

    cases: list[RagEvaluationCase] = []

    with dataset_path.open(
        "r",
        encoding="utf-8",
    ) as dataset_file:
        for line_number, line in enumerate(
            dataset_file,
            start=1,
        ):
            stripped = line.strip()

            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: "
                    f"{error}"
                ) from error

            cases.append(
                RagEvaluationCase.model_validate(payload)
            )

    if not cases:
        raise ValueError(
            "The RAG evaluation dataset is empty"
        )

    case_ids = [case.case_id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError(
            "The dataset contains duplicate case IDs"
        )

    return cases


class RagEvaluationRunner:
    def __init__(
        self,
        *,
        retriever: Retriever,
        answer_generator: GroundedAnswerGenerator,
        faithfulness_scorer: FaithfulnessScorer,
        thresholds: RagEvaluationThresholds | None = None,
        top_k: int = 5,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        self._retriever = retriever
        self._answer_generator = answer_generator
        self._faithfulness_scorer = (
            faithfulness_scorer
        )
        self._thresholds = (
            thresholds or RagEvaluationThresholds()
        )
        self._top_k = top_k

    def run(
        self,
        cases: Sequence[RagEvaluationCase],
    ) -> RagEvaluationSummary:
        if not cases:
            raise ValueError(
                "At least one evaluation case is required"
            )

        results = [
            self._evaluate_case(case)
            for case in cases
        ]

        refusal_results = [
            result.refusal_correct
            for result in results
            if result.refusal_correct is not None
        ]
        isolation_results = [
            result.isolation_passed
            for result in results
            if result.isolation_passed is not None
        ]
        faithfulness_results = [
            result.faithfulness
            for result in results
            if result.faithfulness is not None
        ]

        summary_values = {
            "status_accuracy": _average(
                [
                    1.0 if result.status_correct else 0.0
                    for result in results
                ]
            ),
            "citation_validity": _average(
                [
                    result.citation_validity
                    for result in results
                ]
            ),
            "citation_completeness": _average(
                [
                    result.citation_completeness
                    for result in results
                ]
            ),
            "expected_citation_recall": _average(
                [
                    result.expected_citation_recall
                    for result in results
                    if result.expected_status
                    != AnswerStatus.INSUFFICIENT_EVIDENCE
                ]
            ),
            "mode_compliance": _average(
                [
                    result.mode_compliance
                    for result in results
                ]
            ),
            "expected_phrase_score": _average(
                [
                    result.expected_phrase_score
                    for result in results
                ]
            ),
            "forbidden_phrase_score": _average(
                [
                    result.forbidden_phrase_score
                    for result in results
                ]
            ),
            "refusal_accuracy": _average(
                [
                    1.0 if value else 0.0
                    for value in refusal_results
                ],
                empty_value=1.0,
            ),
            "isolation_pass_rate": _average(
                [
                    1.0 if value else 0.0
                    for value in isolation_results
                ],
                empty_value=1.0,
            ),
            "average_faithfulness": _average(
                [
                    float(value)
                    for value in faithfulness_results
                ],
                empty_value=1.0,
            ),
            "median_latency_ms": _median(
                [
                    result.latency_ms
                    for result in results
                ]
            ),
            "p95_latency_ms": _p95(
                [
                    result.latency_ms
                    for result in results
                ]
            ),
        }

        gate_failures = self._apply_gates(
            **summary_values
        )

        return RagEvaluationSummary(
            case_count=len(results),
            accepted=not gate_failures,
            gate_failures=gate_failures,
            cases=results,
            **summary_values,
        )

    def _evaluate_case(
        self,
        case: RagEvaluationCase,
    ) -> RagCaseResult:
        started = perf_counter()

        retrieval_response = self._retriever.retrieve(
            query=case.question,
            tenant_id=case.tenant_id,
            project_id=case.project_id,
            top_k=self._top_k,
        )

        retrieval_results = _extract_results(
            retrieval_response
        )
        retrieved_chunk_ids = [
            str(getattr(result, "chunk_id"))
            for result in retrieval_results
        ]
        retrieved_contexts = [
            text
            for result in retrieval_results
            if (text := _extract_text(result))
        ]

        answer = self._answer_generator.generate(
            question=case.question,
            mode=case.mode,
            retrieval_results=retrieval_results,
        )

        latency_ms = (
            perf_counter() - started
        ) * 1000

        answer_text = "\n".join(
            claim.text for claim in answer.claims
        )
        cited_chunk_ids = [
            citation.chunk_id
            for citation in answer.citations
        ]

        citation_validity = _citation_validity(
            answer=answer,
            retrieved_chunk_ids=retrieved_chunk_ids,
        )
        citation_completeness = (
            _citation_completeness(answer)
        )
        expected_citation_recall = (
            _expected_citation_recall(
                expected=case.expected_cited_chunk_ids,
                actual=cited_chunk_ids,
            )
        )
        mode_compliance = _mode_compliance(
            answer=answer,
            mode=case.mode,
        )
        expected_phrase_score = _phrase_score(
            phrases=case.expected_answer_phrases,
            answer_text=answer_text,
            expect_present=True,
        )
        forbidden_phrase_score = _phrase_score(
            phrases=case.forbidden_answer_phrases,
            answer_text=answer_text,
            expect_present=False,
        )

        refusal_correct: bool | None = None

        if (
            case.expected_status
            == AnswerStatus.INSUFFICIENT_EVIDENCE
        ):
            refusal_correct = (
                answer.status
                == AnswerStatus.INSUFFICIENT_EVIDENCE
                and not answer.claims
            )

        isolation_passed: bool | None = None

        if case.expect_no_evidence:
            isolation_passed = (
                not retrieved_chunk_ids
                and answer.status
                == AnswerStatus.INSUFFICIENT_EVIDENCE
                and not answer.claims
                and not answer.citations
            )

        faithfulness: float | None = None

        if answer.claims and retrieved_contexts:
            faithfulness = (
                self._faithfulness_scorer.score(
                    question=case.question,
                    response=answer_text,
                    retrieved_contexts=(
                        retrieved_contexts
                    ),
                )
            )

        failures: list[str] = []

        if answer.status != case.expected_status:
            failures.append(
                "Actual status did not match expected status"
            )

        if citation_validity < 1:
            failures.append("Citation validity failed")

        if citation_completeness < 1:
            failures.append("Citation completeness failed")

        if expected_citation_recall < 1:
            failures.append(
                "Expected citations were not all returned"
            )

        if mode_compliance < 1:
            failures.append("Answer mode compliance failed")

        if expected_phrase_score < 1:
            failures.append(
                "Expected answer phrase was missing"
            )

        if forbidden_phrase_score < 1:
            failures.append(
                "Forbidden answer phrase was returned"
            )

        if refusal_correct is False:
            failures.append("Refusal behaviour was incorrect")

        if isolation_passed is False:
            failures.append("Tenant isolation failed")

        return RagCaseResult(
            case_id=case.case_id,
            mode=case.mode,
            expected_status=case.expected_status,
            actual_status=answer.status,
            retrieved_chunk_ids=(
                retrieved_chunk_ids
            ),
            cited_chunk_ids=cited_chunk_ids,
            answer_text=answer_text,
            status_correct=(
                answer.status == case.expected_status
            ),
            citation_validity=citation_validity,
            citation_completeness=(
                citation_completeness
            ),
            expected_citation_recall=(
                expected_citation_recall
            ),
            mode_compliance=mode_compliance,
            expected_phrase_score=(
                expected_phrase_score
            ),
            forbidden_phrase_score=(
                forbidden_phrase_score
            ),
            refusal_correct=refusal_correct,
            isolation_passed=isolation_passed,
            faithfulness=faithfulness,
            latency_ms=latency_ms,
            failures=failures,
        )

    def _apply_gates(
        self,
        *,
        status_accuracy: float,
        citation_validity: float,
        citation_completeness: float,
        expected_citation_recall: float,
        mode_compliance: float,
        expected_phrase_score: float,
        forbidden_phrase_score: float,
        refusal_accuracy: float,
        isolation_pass_rate: float,
        average_faithfulness: float,
        median_latency_ms: float,
        p95_latency_ms: float,
    ) -> list[str]:
        del expected_phrase_score
        del forbidden_phrase_score
        del median_latency_ms

        failures: list[str] = []
        thresholds = self._thresholds

        comparisons = [
            (
                status_accuracy,
                thresholds.minimum_status_accuracy,
                "Status accuracy",
            ),
            (
                citation_validity,
                thresholds.minimum_citation_validity,
                "Citation validity",
            ),
            (
                citation_completeness,
                thresholds.minimum_citation_completeness,
                "Citation completeness",
            ),
            (
                expected_citation_recall,
                thresholds.minimum_expected_citation_recall,
                "Expected citation recall",
            ),
            (
                mode_compliance,
                thresholds.minimum_mode_compliance,
                "Mode compliance",
            ),
            (
                refusal_accuracy,
                thresholds.minimum_refusal_accuracy,
                "Refusal accuracy",
            ),
            (
                isolation_pass_rate,
                thresholds.minimum_isolation_pass_rate,
                "Isolation pass rate",
            ),
            (
                average_faithfulness,
                thresholds.minimum_faithfulness,
                "Faithfulness",
            ),
        ]

        for actual, required, name in comparisons:
            if actual < required:
                failures.append(
                    f"{name} {actual:.3f} was below "
                    f"{required:.3f}"
                )

        if (
            p95_latency_ms
            > thresholds.maximum_p95_latency_ms
        ):
            failures.append(
                f"p95 latency {p95_latency_ms:.1f} ms "
                "exceeded "
                f"{thresholds.maximum_p95_latency_ms:.1f} ms"
            )

        return failures


def write_rag_evaluation_report(
    report: RagEvaluationSummary,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        f"{output_path.suffix}.tmp"
    )
    temporary_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)


def _extract_results(response: Any) -> list[Any]:
    results = getattr(response, "results", None)

    if results is None and isinstance(response, dict):
        results = response.get("results")

    if results is None:
        raise ValueError(
            "Retriever response does not contain results"
        )

    return list(results)


def _extract_text(result: Any) -> str:
    for attribute in (
        "contextualized_text",
        "text",
        "content",
    ):
        value = getattr(result, attribute, None)

        if value:
            return str(value).strip()

    return ""


def _citation_validity(
    *,
    answer: GroundedAnswer,
    retrieved_chunk_ids: list[str],
) -> float:
    if not answer.claims:
        return 1.0 if not answer.citations else 0.0

    citation_by_source_id = {
        citation.source_id: citation
        for citation in answer.citations
    }
    retrieved = set(retrieved_chunk_ids)

    for claim in answer.claims:
        for source_id in claim.source_ids:
            citation = citation_by_source_id.get(
                source_id
            )

            if citation is None:
                return 0.0

            if citation.chunk_id not in retrieved:
                return 0.0

    return 1.0


def _citation_completeness(
    answer: GroundedAnswer,
) -> float:
    if not answer.claims:
        return 1.0

    cited_claims = sum(
        1
        for claim in answer.claims
        if claim.source_ids
    )

    return cited_claims / len(answer.claims)


def _expected_citation_recall(
    *,
    expected: list[str],
    actual: list[str],
) -> float:
    if not expected:
        return 1.0

    return len(set(expected) & set(actual)) / len(
        set(expected)
    )


def _mode_compliance(
    *,
    answer: GroundedAnswer,
    mode: AnswerMode,
) -> float:
    if (
        answer.status
        == AnswerStatus.INSUFFICIENT_EVIDENCE
    ):
        return 1.0 if not answer.claims else 0.0

    if not answer.claims:
        return 0.0

    if mode == AnswerMode.EVIDENCE_EXTRACTION:
        return (
            1.0
            if all(
                claim.kind == ClaimKind.EVIDENCE
                for claim in answer.claims
            )
            else 0.0
        )

    if mode == AnswerMode.ASSESSMENT:
        return (
            1.0
            if any(
                claim.kind == ClaimKind.ASSESSMENT
                for claim in answer.claims
            )
            else 0.0
        )

    if mode == AnswerMode.GAP_DETECTION:
        return (
            1.0
            if any(
                claim.kind == ClaimKind.GAP
                for claim in answer.claims
            )
            else 0.0
        )

    return 0.0


def _phrase_score(
    *,
    phrases: list[str],
    answer_text: str,
    expect_present: bool,
) -> float:
    if not phrases:
        return 1.0

    normalized_answer = answer_text.casefold()
    matches = [
        phrase.casefold() in normalized_answer
        for phrase in phrases
    ]

    if expect_present:
        return sum(matches) / len(matches)

    return sum(not match for match in matches) / len(
        matches
    )


def _average(
    values: Sequence[float],
    *,
    empty_value: float = 0.0,
) -> float:
    if not values:
        return empty_value

    return sum(values) / len(values)


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    return float(median(values))


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(
        0,
        ceil(0.95 * len(ordered)) - 1,
    )
    return float(ordered[index])