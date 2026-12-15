from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from document_ingestion.answer_generator import (
    CitationValidationError,
    GroundedAnswerGenerator,
)
from document_ingestion.answer_models import (
    AnswerMode,
    AnswerStatus,
    ClaimKind,
    ModelAnswerClaim,
    ModelAnswerDraft,
)
from document_ingestion.context_builder import (
    GroundedContextBuilder,
)
from document_ingestion.rag_service import (
    RegIntelRagService,
)


class FakeRetrievalResult(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    headings: list[str]
    page_numbers: list[int]
    contextualized_text: str


class FakeStructuredModel:
    def __init__(
        self,
        response: ModelAnswerDraft,
    ) -> None:
        self.response = response
        self.calls = 0
        self.user_prompt = ""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> ModelAnswerDraft:
        self.calls += 1
        self.user_prompt = user_prompt
        return self.response


class FakeRetrievalResponse:
    def __init__(
        self,
        results: list[FakeRetrievalResult],
    ) -> None:
        self.results = results


class FakeRetriever:
    def __init__(
        self,
        results: list[FakeRetrievalResult],
    ) -> None:
        self.results = results
        self.arguments: dict[str, Any] = {}

    def retrieve(self, **kwargs: Any) -> Any:
        self.arguments = kwargs
        return FakeRetrievalResponse(self.results)


def make_result() -> FakeRetrievalResult:
    return FakeRetrievalResult(
        chunk_id="chunk-risk-001",
        document_id="document-001",
        document_name="Risk Management Report.pdf",
        headings=[
            "Risk management",
            "Residual risks",
        ],
        page_numbers=[42],
        contextualized_text=(
            "Residual risks are communicated to users "
            "in the instructions for use."
        ),
    )


def test_context_builder_preserves_provenance() -> None:
    context = GroundedContextBuilder().build(
        [make_result()]
    )

    assert len(context.sources) == 1
    assert context.sources[0].source_id == "S1"
    assert context.sources[0].chunk_id == (
        "chunk-risk-001"
    )
    assert context.sources[0].page_numbers == [42]
    assert "Risk Management Report.pdf" in (
        context.rendered_context
    )
    assert "pages=42" in context.rendered_context


def test_generator_returns_validated_citation() -> None:
    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text=(
                        "The documentation states that "
                        "residual risks are communicated "
                        "through the instructions for use."
                    ),
                    kind=ClaimKind.ASSESSMENT,
                    source_ids=["S1"],
                )
            ],
        )
    )

    generator = GroundedAnswerGenerator(model=model)

    answer = generator.generate(
        question=(
            "How are residual risks communicated?"
        ),
        mode=AnswerMode.ASSESSMENT,
        retrieval_results=[make_result()],
    )

    assert answer.status == AnswerStatus.ANSWERED
    assert answer.citations[0].source_id == "S1"
    assert answer.citations[0].chunk_id == (
        "chunk-risk-001"
    )
    assert answer.citations[0].page_numbers == [42]


def test_generator_rejects_invented_source() -> None:
    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text="Unsupported assertion.",
                    kind=ClaimKind.ASSESSMENT,
                    source_ids=["S99"],
                )
            ],
        )
    )

    generator = GroundedAnswerGenerator(model=model)

    with pytest.raises(
        CitationValidationError,
        match="unknown source IDs",
    ):
        generator.generate(
            question="What does the report state?",
            mode=AnswerMode.ASSESSMENT,
            retrieval_results=[make_result()],
        )


def test_extraction_mode_requires_verbatim_text() -> None:
    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text=(
                        "Residual risks are sent to "
                        "customers in the user manual."
                    ),
                    kind=ClaimKind.EVIDENCE,
                    source_ids=["S1"],
                )
            ],
        )
    )

    generator = GroundedAnswerGenerator(model=model)

    with pytest.raises(
        CitationValidationError,
        match="not verbatim",
    ):
        generator.generate(
            question="Extract the residual-risk statement.",
            mode=AnswerMode.EVIDENCE_EXTRACTION,
            retrieval_results=[make_result()],
        )


def test_extraction_mode_accepts_verbatim_text() -> None:
    exact_text = (
        "Residual risks are communicated to users "
        "in the instructions for use."
    )

    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text=exact_text,
                    kind=ClaimKind.EVIDENCE,
                    source_ids=["S1"],
                )
            ],
        )
    )

    generator = GroundedAnswerGenerator(model=model)

    answer = generator.generate(
        question="Extract the residual-risk statement.",
        mode=AnswerMode.EVIDENCE_EXTRACTION,
        retrieval_results=[make_result()],
    )

    assert answer.claims[0].text == exact_text


def test_no_retrieval_results_refuses_without_model() -> None:
    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[],
        )
    )

    generator = GroundedAnswerGenerator(model=model)

    answer = generator.generate(
        question="What is the maintenance interval?",
        mode=AnswerMode.ASSESSMENT,
        retrieval_results=[],
    )

    assert answer.status == (
        AnswerStatus.INSUFFICIENT_EVIDENCE
    )
    assert answer.claims == []
    assert model.calls == 0


def test_rag_service_propagates_trusted_scope() -> None:
    retriever = FakeRetriever([make_result()])

    model = FakeStructuredModel(
        ModelAnswerDraft(
            status=AnswerStatus.ANSWERED,
            claims=[
                ModelAnswerClaim(
                    text=(
                        "Residual risks are communicated "
                        "to users in the instructions for use."
                    ),
                    kind=ClaimKind.EVIDENCE,
                    source_ids=["S1"],
                )
            ],
        )
    )

    service = RegIntelRagService(
        retriever=retriever,
        answer_generator=GroundedAnswerGenerator(
            model=model
        ),
    )

    service.ask(
        question="How are residual risks communicated?",
        mode=AnswerMode.EVIDENCE_EXTRACTION,
        tenant_id="tenant-a",
        project_id="project-a",
    )

    assert retriever.arguments["tenant_id"] == "tenant-a"
    assert retriever.arguments["project_id"] == "project-a"
    assert retriever.arguments["top_k"] == 5