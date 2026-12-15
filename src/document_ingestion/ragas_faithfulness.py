from __future__ import annotations

from typing import Any

from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


class RagasFaithfulnessScorer:
    def __init__(
        self,
        *,
        model_name: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        client = OpenAI(
            api_key="ollama",
            base_url=f"{base_url.rstrip('/')}/v1",
        )
        evaluator_llm = llm_factory(
            model_name,
            provider="openai",
            client=client,
        )

        self._metric = Faithfulness(llm=evaluator_llm)

    def score(
        self,
        *,
        question: str,
        response: str,
        retrieved_contexts: list[str],
    ) -> float:
        if not response.strip():
            raise ValueError(
                "response must not be empty"
            )

        if not retrieved_contexts:
            raise ValueError(
                "retrieved_contexts must not be empty"
            )

        result: Any = self._metric.score(
            user_input=question,
            response=response,
            retrieved_contexts=retrieved_contexts,
        )

        value = getattr(result, "value", result)
        score = float(value)

        if score < 0 or score > 1:
            raise ValueError(
                f"Faithfulness score is outside 0..1: {score}"
            )

        return score
