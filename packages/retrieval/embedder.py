"""
Provider-abstracted embedding generator.

Supports:
  - OpenAI (text-embedding-3-small / text-embedding-3-large)
  - Anthropic voyage embeddings (stub — add voyage-ai client when needed)
  - Local sentence-transformers (stub)
  - Random (deterministic stub — for testing without any API key)

All providers expose the same interface:
    embed_texts(texts: list[str]) -> list[list[float]]
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)

_RETRY_ATTEMPTS = 3
_RETRY_DELAY_S = 2.0


def _with_retry(
    fn, *args, attempts: int = _RETRY_ATTEMPTS, delay: float = _RETRY_DELAY_S, **kwargs
):
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == attempts:
                raise
            logger.warning(
                "Embedding attempt %d/%d failed: %s — retrying in %.1fs",
                attempt,
                attempts,
                exc,
                delay,
            )
            time.sleep(delay * attempt)


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts.

        Parameters
        ----------
        texts
            Input texts to embed in order.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text in the same order.
        """

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string.

        Parameters
        ----------
        text
            Input text to embed.

        Returns
        -------
        list[float]
            Embedding vector for the input text.
        """
        return self.embed_texts([text])[0]


class OpenAIEmbedder(BaseEmbedder):
    """Embedding backend powered by the OpenAI embeddings API.

    Parameters
    ----------
    model
        Embedding model identifier to call.
    batch_size
        Number of texts to send per API request.
    api_key
        Explicit API key override. Falls back to the OpenAI client defaults when omitted.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        batch_size: int = 100,
        api_key: str | None = None,
        embedding_dim: int | None = None,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("openai package is required: pip install openai") from e

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._batch_size = batch_size
        self._embedding_dim = embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            # OpenAI replaces newlines with spaces internally, but let's be explicit
            batch = [t.replace("\n", " ") for t in batch]

            request: dict[str, Any] = {"input": batch, "model": self._model}
            if self._embedding_dim is not None:
                request["dimensions"] = self._embedding_dim
            response = _with_retry(self._client.embeddings.create, **request)
            batch_embeddings = [
                item.embedding for item in sorted(response.data, key=lambda x: x.index)
            ]
            all_embeddings.extend(batch_embeddings)
            logger.debug("Embedded batch %d-%d via OpenAI", i, i + len(batch))

        return all_embeddings


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local sentence-transformers embedder.

    Parameters
    ----------
    model
        Hugging Face model identifier to load locally.
    batch_size
        Number of texts to encode per inference batch.
    """

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError("sentence-transformers package is required") from e

        self._model = SentenceTransformer(model)
        self._batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()


class RandomEmbedder(BaseEmbedder):
    """Deterministic pseudo-random embedder for tests and local development.

    Parameters
    ----------
    embedding_dim
        Length of each generated embedding vector.
    seed
        Seed for the internal random number generator.
    """

    def __init__(self, embedding_dim: int = 1536, seed: int = 42) -> None:
        import random as _random

        self._dim = embedding_dim
        self._rng = _random.Random(seed)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic random embeddings for each input text.

        Parameters
        ----------
        texts
            Input texts to embed (content is ignored; only length matters).

        Returns
        -------
        list[list[float]]
            One random embedding vector per input text.
        """
        if not texts:
            return []
        return [[self._rng.uniform(-1.0, 1.0) for _ in range(self._dim)] for _ in texts]


class HashingEmbedder(BaseEmbedder):
    """Lightweight local feature-hashing embedder for no-paid-API workflows.

    This backend is deterministic and content-aware, but it is lexical rather
    than semantic. It is intended for local demos and smoke tests where BM25 is
    also enabled, not as a substitute for a production embedding model.

    Parameters
    ----------
    embedding_dim
        Length of each generated vector. This must match the pgvector column.
    """

    _TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

    def __init__(self, embedding_dim: int = 1536) -> None:
        self._dim = embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with signed unigram and bigram feature hashing.

        Parameters
        ----------
        texts
            Input texts to embed.

        Returns
        -------
        list[list[float]]
            L2-normalized vectors in input order.
        """
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        tokens = self._TOKEN_PATTERN.findall(text.casefold())
        features = [*tokens, *(f"{left}::{right}" for left, right in zip(tokens, tokens[1:]))]
        vector = [0.0] * self._dim
        for feature in features:
            digest = hashlib.blake2b(
                feature.encode("utf-8"),
                digest_size=8,
                person=b"regintel",
            ).digest()
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector


def get_embedder(
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
    batch_size: int = 100,
    embedding_dim: int = 1536,
) -> BaseEmbedder:
    """Create an embedder for the configured provider.

    Parameters
    ----------
    provider
        Backend name. Supported values are ``"openai"``, ``"local"``, and ``"random"``.
    model
        Optional provider-specific model override.
    api_key
        Optional API key override for remote providers.
    batch_size
        Number of texts to process per batch where supported.
    embedding_dim
        Required vector length for fixed-dimension storage.

    Returns
    -------
    BaseEmbedder
        Configured embedder implementation.

    Raises
    ------
    ValueError
        If ``provider`` is not a supported backend.
    """
    if provider == "openai":
        return OpenAIEmbedder(
            model=model or "text-embedding-3-small",
            batch_size=batch_size,
            api_key=api_key,
            embedding_dim=embedding_dim,
        )
    if provider == "local":
        return SentenceTransformerEmbedder(
            model=model or "BAAI/bge-small-en-v1.5",
            batch_size=batch_size,
        )
    if provider == "random":
        return RandomEmbedder(
            embedding_dim=embedding_dim,
        )
    if provider == "hashing":
        return HashingEmbedder(embedding_dim=embedding_dim)
    raise ValueError(
        f"Unknown embedding provider: {provider!r}. "
        "Choose 'openai', 'local', 'hashing', or 'random'."
    )
