from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from document_ingestion.embeddings import EmbeddingError, LocalEmbeddingService


class FakeEmbeddingModel:
    def __init__(self, embeddings: Any) -> None:
        self.embeddings = embeddings
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        self.calls.append({"texts": texts, **kwargs})
        return self.embeddings


def test_embeds_normalized_documents_as_float32() -> None:
    model = FakeEmbeddingModel([[1.0, 0.0], [0.0, 1.0]])
    service = LocalEmbeddingService(
        model_name="fake-model",
        model=model,
        expected_dimensions=2,
        batch_size=8,
    )

    embeddings = service.embed_documents(["first", "second"])

    assert embeddings.dtype == np.float32
    assert embeddings.shape == (2, 2)
    assert model.calls == [
        {
            "texts": ["first", "second"],
            "batch_size": 8,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": True,
        }
    ]


@pytest.mark.parametrize("texts", [[], ["valid", " "]])
def test_rejects_missing_or_empty_text(texts: list[str]) -> None:
    service = LocalEmbeddingService(
        model=FakeEmbeddingModel([[1.0, 0.0]]),
        expected_dimensions=2,
    )

    with pytest.raises(EmbeddingError):
        service.embed_documents(texts)


def test_rejects_invalid_embedding_shape() -> None:
    service = LocalEmbeddingService(
        model=FakeEmbeddingModel([1.0, 0.0]),
        expected_dimensions=2,
    )

    with pytest.raises(EmbeddingError, match="invalid shape"):
        service.embed_documents(["document"])


def test_rejects_unexpected_embedding_dimensions() -> None:
    service = LocalEmbeddingService(
        model=FakeEmbeddingModel([[1.0, 0.0, 0.0]]),
        expected_dimensions=2,
    )

    with pytest.raises(EmbeddingError, match="Expected 2 dimensions"):
        service.embed_documents(["document"])


def test_rejects_non_finite_embeddings() -> None:
    service = LocalEmbeddingService(
        model=FakeEmbeddingModel([[np.nan, 0.0]]),
        expected_dimensions=2,
    )

    with pytest.raises(EmbeddingError, match="non-finite"):
        service.embed_documents(["document"])
