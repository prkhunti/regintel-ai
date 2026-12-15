from pathlib import Path

import numpy as np
import pytest

from document_ingestion.chunk_loader import (
    ChunkLoadingError,
    load_chunks_jsonl,
)
from document_ingestion.indexer import (
    DocumentChunkIndexer,
)
from document_ingestion.models import (
    DocumentChunkRecord,
)


class FakeEmbeddingService:
    model_name = "fake-embedding-model"

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        return np.asarray(
            [
                [float(index), 0.5, 1.0]
                for index, _ in enumerate(
                    texts,
                    start=1,
                )
            ],
            dtype=np.float32,
        )


class FakeChunkStore:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def upsert_chunks(
        self,
        **arguments: object,
    ) -> int:
        self.calls.append(arguments)
        return len(arguments["chunks"])


def make_chunk(
    chunk_id: str,
    chunk_index: int,
) -> DocumentChunkRecord:
    return DocumentChunkRecord(
        chunk_id=chunk_id,
        document_id="document-001",
        chunk_index=chunk_index,
        source_name="risk-management.pdf",
        document_version="v1",
        text=f"Raw text {chunk_index}",
        contextualized_text=(
            f"Risk Management\n"
            f"Residual risk {chunk_index}"
        ),
        token_count=5,
        headings=["Risk Management"],
        page_numbers=[chunk_index + 1],
    )


def write_chunks(
    destination: Path,
    chunks: list[DocumentChunkRecord],
) -> None:
    destination.write_text(
        "".join(
            f"{chunk.model_dump_json()}\n"
            for chunk in chunks
        ),
        encoding="utf-8",
    )


def test_indexes_valid_chunk_file(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"

    write_chunks(
        chunks_path,
        [
            make_chunk("chunk-001", 0),
            make_chunk("chunk-002", 1),
        ],
    )

    store = FakeChunkStore()

    indexer = DocumentChunkIndexer(
        embedding_service=(
            FakeEmbeddingService()
        ),
        chunk_store=store,
    )

    summary = indexer.index_file(
        chunks_path,
        tenant_id="tenant-001",
        project_id="project-001",
    )

    assert summary.indexed_chunk_count == 2
    assert summary.embedding_dimensions == 3
    assert len(store.calls) == 1

    assert (
        store.calls[0]["tenant_id"]
        == "tenant-001"
    )


def test_loader_rejects_duplicate_chunk_ids(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    duplicate = make_chunk("chunk-001", 0)

    write_chunks(
        chunks_path,
        [duplicate, duplicate],
    )

    with pytest.raises(
        ChunkLoadingError,
        match="Duplicate chunk ID",
    ):
        load_chunks_jsonl(chunks_path)


def test_loader_rejects_multiple_documents(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"

    first = make_chunk("chunk-001", 0)
    second = make_chunk("chunk-002", 1)
    second.document_id = "document-002"

    write_chunks(
        chunks_path,
        [first, second],
    )

    with pytest.raises(
        ChunkLoadingError,
        match="exactly one document",
    ):
        load_chunks_jsonl(chunks_path)