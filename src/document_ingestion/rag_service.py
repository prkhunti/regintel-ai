from __future__ import annotations

from typing import Any, Protocol

from document_ingestion.answer_generator import (
    GroundedAnswerGenerator,
)
from document_ingestion.answer_models import (
    AnswerMode,
    GroundedAnswer,
)


class Retriever(Protocol):
    def retrieve(self, **kwargs: Any) -> Any:
        ...


class RegIntelRagService:
    def __init__(
        self,
        *,
        retriever: Retriever,
        answer_generator: GroundedAnswerGenerator,
    ) -> None:
        self._retriever = retriever
        self._answer_generator = answer_generator

    def ask(
        self,
        *,
        question: str,
        mode: AnswerMode,
        tenant_id: str,
        project_id: str,
        top_k: int = 5,
    ) -> GroundedAnswer:
        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("question must not be empty")

        if not tenant_id.strip():
            raise ValueError("tenant_id must not be empty")

        if not project_id.strip():
            raise ValueError("project_id must not be empty")

        retrieval_response = self._retriever.retrieve(
            query=normalized_question,
            tenant_id=tenant_id,
            project_id=project_id,
            top_k=top_k,
        )

        results = getattr(
            retrieval_response,
            "results",
            None,
        )

        if results is None and isinstance(
            retrieval_response,
            dict,
        ):
            results = retrieval_response.get("results")

        if results is None:
            raise ValueError(
                "Retriever response does not contain results"
            )

        return self._answer_generator.generate(
            question=normalized_question,
            mode=mode,
            retrieval_results=results,
        )