from collections.abc import Sequence
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)
EXPECTED_EMBEDDING_DIMENSIONS = 384


class EmbeddingError(RuntimeError):
    """Raised when valid embeddings cannot be generated."""


class LocalEmbeddingService:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        model: Any | None = None,
        expected_dimensions: int = (
            EXPECTED_EMBEDDING_DIMENSIONS
        ),
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.expected_dimensions = expected_dimensions
        self.batch_size = batch_size

        self.model = model or SentenceTransformer(
            model_name
        )

    def _embed(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        if not texts:
            raise EmbeddingError(
                "At least one text is required."
            )

        normalized_texts = [
            text.strip()
            for text in texts
        ]

        if any(not text for text in normalized_texts):
            raise EmbeddingError(
                "Embedding input contains empty text."
            )

        embeddings = self.model.encode(
            normalized_texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise EmbeddingError(
                "Embedding model returned an invalid shape."
            )

        if (
            embeddings.shape[1]
            != self.expected_dimensions
        ):
            raise EmbeddingError(
                f"Expected {self.expected_dimensions} "
                f"dimensions, received "
                f"{embeddings.shape[1]}."
            )

        if not np.isfinite(embeddings).all():
            raise EmbeddingError(
                "Embedding model returned "
                "non-finite values."
            )

        return embeddings

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        return self._embed(texts)

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        return self._embed([query])[0]