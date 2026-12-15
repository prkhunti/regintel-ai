from __future__ import annotations

from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from document_ingestion.answer_models import (
    ModelAnswerDraft,
)


class StructuredAnswerModel(Protocol):
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> ModelAnswerDraft:
        ...


class OllamaStructuredAnswerModel:
    def __init__(
        self,
        *,
        model_name: str = "qwen3:8b",
        temperature: float = 0.0,
        context_window: int = 16_384,
    ) -> None:
        model = ChatOllama(
            model=model_name,
            temperature=temperature,
            num_ctx=context_window,
        )

        self._structured_model = (
            model.with_structured_output(
                ModelAnswerDraft,
                method="json_schema",
            )
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> ModelAnswerDraft:
        response = self._structured_model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

        if isinstance(response, ModelAnswerDraft):
            return response

        return ModelAnswerDraft.model_validate(response)