from __future__ import annotations

from pathlib import Path

import pytest

from document_ingestion.chunk_loader import ChunkLoadingError, load_chunks_jsonl
from document_ingestion.models import DocumentChunkRecord


def create_chunk(
    *,
    chunk_id: str = "chunk-001",
    document_id: str = "document-001",
    chunk_index: int = 0,
) -> DocumentChunkRecord:
    return DocumentChunkRecord(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        source_name="document.pdf",
        document_version="v1",
        text="Raw text",
        contextualized_text="Heading\nRaw text",
        token_count=4,
        headings=["Heading"],
        page_numbers=[1],
    )


def write_chunks(path: Path, chunks: list[DocumentChunkRecord]) -> None:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )


def test_loads_valid_chunks_and_skips_blank_lines(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    first = create_chunk()
    second = create_chunk(chunk_id="chunk-002", chunk_index=1)
    source.write_text(
        f"{first.model_dump_json()}\n\n{second.model_dump_json()}\n",
        encoding="utf-8",
    )

    records = load_chunks_jsonl(source)

    assert records == [first, second]


def test_rejects_invalid_chunk_with_line_number(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    source.write_text("\n{}\n", encoding="utf-8")

    with pytest.raises(ChunkLoadingError, match="Invalid chunk at line 2"):
        load_chunks_jsonl(source)


def test_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    write_chunks(source, [create_chunk(), create_chunk(chunk_index=1)])

    with pytest.raises(ChunkLoadingError, match="Duplicate chunk ID at line 2"):
        load_chunks_jsonl(source)


def test_rejects_chunks_from_multiple_documents(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    write_chunks(
        source,
        [
            create_chunk(),
            create_chunk(
                chunk_id="chunk-002",
                document_id="document-002",
                chunk_index=1,
            ),
        ],
    )

    with pytest.raises(ChunkLoadingError, match="exactly one document"):
        load_chunks_jsonl(source)


def test_rejects_empty_chunks_file(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    source.write_text("\n", encoding="utf-8")

    with pytest.raises(ChunkLoadingError, match="contains no records"):
        load_chunks_jsonl(source)
