from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Protocol

from document_ingestion.models import RetrievalResult

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class PairScorer(Protocol):
    """Interface used to make the reranker independently testable."""

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


class SentenceTransformerCrossEncoderScorer:
    """Local cross-encoder implementation backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
        )
        self._batch_size = batch_size

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []

        predictions = self._model.predict(
            list(pairs),
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        scores = [float(value) for value in predictions]

        if any(not isfinite(score) for score in scores):
            raise ValueError("Cross-encoder returned a non-finite score")

        return scores


class LocalCrossEncoderReranker:
    def __init__(self, scorer: PairScorer) -> None:
        self._scorer = scorer

    def rerank(
        self,
        *,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int,
    ) -> list[RetrievalResult]:
        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("query must not be empty")

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        if not results:
            return []

        indexed_results = list(enumerate(results, start=1))
        pairs: list[tuple[str, str]] = []

        for _, result in indexed_results:
            passage = self._passage_text(result)

            if not passage:
                raise ValueError(f"Retrieval result {result.chunk_id!r} has no passage text")

            pairs.append((normalized_query, passage))

        scores = self._scorer.score(pairs)

        if len(scores) != len(indexed_results):
            raise ValueError(
                "Cross-encoder returned a different number of scores than the number of candidates"
            )

        scored_results: list[RetrievalResult] = []

        for (original_rank, result), score in zip(
            indexed_results,
            scores,
            strict=True,
        ):
            scored_results.append(
                result.model_copy(
                    update={
                        "reranker_score": score,
                        "original_rank": original_rank,
                    }
                )
            )

        scored_results.sort(
            key=lambda result: (
                -float(result.reranker_score),
                int(result.original_rank),
                result.chunk_id,
            )
        )

        return scored_results[:top_k]

    @staticmethod
    def _passage_text(result: RetrievalResult) -> str:
        contextualized_text = getattr(result, "contextualized_text", None)

        if contextualized_text:
            return str(contextualized_text).strip()

        text = getattr(result, "text", None)

        if text:
            return str(text).strip()

        return ""
