"""Unit tests for the no-paid-API local hashing embedder."""

from __future__ import annotations

import math

import pytest

from packages.retrieval.embedder import HashingEmbedder, get_embedder


def test_hashing_embedder_is_deterministic_and_fixed_dimension() -> None:
    embedder = HashingEmbedder(embedding_dim=128)
    first = embedder.embed_single("clinical evidence and device safety")
    second = embedder.embed_single("clinical evidence and device safety")
    assert first == second
    assert len(first) == 128
    assert math.sqrt(sum(value * value for value in first)) == pytest.approx(1.0)


def test_hashing_embedder_changes_with_content() -> None:
    embedder = HashingEmbedder(embedding_dim=128)
    assert embedder.embed_single("clinical evidence") != embedder.embed_single(
        "software architecture"
    )


def test_factory_accepts_hashing_provider() -> None:
    embedder = get_embedder(provider="hashing", embedding_dim=64)
    assert isinstance(embedder, HashingEmbedder)
    assert len(embedder.embed_single("test")) == 64
