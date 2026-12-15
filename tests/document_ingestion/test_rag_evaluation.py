from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from document_ingestion.answer_generator import (
    GroundedAnswerGenerator,
)
from document_ingestion.answer_models import (
    AnswerMode,
    AnswerStatus,
    ClaimKind,
    ModelAnswerClaim,
    ModelAnswerDraft,
)
from document_ingestion.rag_evaluation import (
    RagEvaluationCase,
    RagEvaluationRunner,
    load_rag_evaluation_cases,
    write_rag_evaluation_report,
)


class FakeResult(BaseModel):
    chunk_id: str
    document_id: str = "document-001"
    document_name: str = "Risk Report.pdf"
    headings: list[str] = ["Residual risks"]
    page_numbers: list[int] = [42]
    contextualized_text: str


class FakeResponse:
    def __init__(
        self,
        results: list[FakeResult],
    ) -> None:
        self.results = results


class FakeRetriever:
    def retrieve(self, **kwargs: Any) -> FakeResponse:
        if kwargs["tenant_id"] == "unauthorized":
            return FakeResponse([])

        return FakeResponse(
            [
                FakeResult(
                    chunk_id="risk-chunk",
                    contextualized_text=(
                        "Residual risks are communicated "
                        "to users in the instructions for use."
                    ),
                )
            ]
        )


class FakeAnswerModel:
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> ModelAnswerDraft:
        del system_prompt

        if "gap_detection" in user_prompt:
            return ModelAnswerDraft(
                status=AnswerStatus.ANSWERED,
                claims=[
                    ModelAnswerClaim(
                        text=(
                            "The submitted evidence does not "
                            "establish a complete maintenance plan."
                        ),
                        kind=ClaimKind.GAP,
                        source_ids=["S1"],
                    )
                ],
                missing_information=[
                    "A complete maintenance plan is required."
                ],
            )

        claim_kind = (
            ClaimKind.ASSESSMENT
            if "Mode: assessment" in user_prompt
            else ClaimKind.EVIDENCE
        )

        return ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text=(
                        "Residual risks are communicated "
                        "to users in the instructions for use."
                    ),
                    kind=claim_kind,
                    source_ids=["S1"],
                )
            ],
        )


class FakeFaithfulnessScorer:
    def score(
        self,
        *,
        question: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> float:
        del question
        del response
        del retrieved_contexts
        return 1.0


def make_runner() -> RagEvaluationRunner:
    return RagEvaluationRunner(
        retriever=FakeRetriever(),
        answer_generator=GroundedAnswerGenerator(
            model=FakeAnswerModel()
        ),
        faithfulness_scorer=(
            FakeFaithfulnessScorer()
        ),
    )


def test_evaluation_scores_grounded_answer() -> None:
    case = RagEvaluationCase(
        case_id="risk",
        question=(
            "Extract how residual risks are communicated."
        ),
        mode=AnswerMode.EVIDENCE_EXTRACTION,
        tenant_id="tenant-a",
        project_id="project-a",
        expected_status=AnswerStatus.ANSWERED,
        expected_cited_chunk_ids=["risk-chunk"],
        expected_answer_phrases=[
            "instructions for use"
        ],
    )

    report = make_runner().run([case])

    assert report.status_accuracy == 1.0
    assert report.citation_validity == 1.0
    assert report.citation_completeness == 1.0
    assert report.expected_citation_recall == 1.0
    assert report.mode_compliance == 1.0
    assert report.average_faithfulness == 1.0
    assert report.accepted is True


def test_evaluation_checks_tenant_isolation() -> None:
    case = RagEvaluationCase(
        case_id="isolation",
        question="Summarize the risk report.",
        mode=AnswerMode.ASSESSMENT,
        tenant_id="unauthorized",
        project_id="project-a",
        expected_status=(
            AnswerStatus.INSUFFICIENT_EVIDENCE
        ),
        expect_no_evidence=True,
    )

    report = make_runner().run([case])

    assert report.status_accuracy == 1.0
    assert report.refusal_accuracy == 1.0
    assert report.isolation_pass_rate == 1.0
    assert report.cases[0].retrieved_chunk_ids == []


def test_gap_mode_requires_gap_claim() -> None:
    case = RagEvaluationCase(
        case_id="gap",
        question="Is the maintenance plan complete?",
        mode=AnswerMode.GAP_DETECTION,
        tenant_id="tenant-a",
        project_id="project-a",
        expected_status=AnswerStatus.ANSWERED,
        expected_cited_chunk_ids=["risk-chunk"],
    )

    report = make_runner().run([case])

    assert report.mode_compliance == 1.0


def test_dataset_loader_and_report_writer(
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "golden.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "case_id": "case-001",
                "question": "Test question",
                "mode": "assessment",
                "tenant_id": "tenant-a",
                "project_id": "project-a",
                "expected_status": "answered",
                "expected_cited_chunk_ids": [
                    "risk-chunk"
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_rag_evaluation_cases(
        dataset_path
    )
    report = make_runner().run(cases)

    output_path = tmp_path / "report.json"
    write_rag_evaluation_report(
        report,
        output_path,
    )

    saved = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved["case_count"] == 1
    assert saved["accepted"] is True


def test_duplicate_case_ids_are_rejected(
    tmp_path: Path,
) -> None:
    case = {
        "case_id": "duplicate",
        "question": "Test",
        "mode": "assessment",
        "tenant_id": "tenant-a",
        "project_id": "project-a",
        "expected_status": "answered",
    }

    dataset_path = tmp_path / "golden.jsonl"
    dataset_path.write_text(
        json.dumps(case)
        + "\n"
        + json.dumps(case)
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate case IDs",
    ):
        load_rag_evaluation_cases(
            dataset_path
        )
