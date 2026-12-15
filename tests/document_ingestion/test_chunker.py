from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_ingestion.chunker import (
    _SEQUENCE_LENGTH_WARNING,
    DocumentChunkingError,
    DocumentChunkingService,
    _suppress_counting_only_sequence_warning,
)


class FakeTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(text.split())


class FakeChunker:
    def __init__(self) -> None:
        bounding_box = SimpleNamespace(
            l=10.0,
            t=20.0,
            r=300.0,
            b=80.0,
            coord_origin=SimpleNamespace(value="TOPLEFT"),
        )

        provenance = SimpleNamespace(
            page_no=3,
            bbox=bounding_box,
        )

        document_item = SimpleNamespace(
            self_ref="#/texts/7",
            label=SimpleNamespace(value="paragraph"),
            prov=[provenance],
        )

        metadata = SimpleNamespace(
            headings=[
                "Risk Management",
                "Residual Risk",
            ],
            captions=[],
            doc_items=[document_item],
        )

        self.chunks = [
            SimpleNamespace(
                text=("Residual risks shall be communicated to users."),
                meta=metadata,
            )
        ]

    def chunk(self, *, dl_doc: object):
        return iter(self.chunks)

    def contextualize(self, *, chunk: object) -> str:
        headings = "\n".join(chunk.meta.headings)
        return f"{headings}\n{chunk.text}"


class SplittableFakeChunker(FakeChunker):
    def __init__(self) -> None:
        super().__init__()
        self.chunks[0].text = "one two three four five six"
        self.chunks[0].meta.headings = []


def test_suppresses_only_transformers_sequence_length_warning() -> None:
    tokenizer = SimpleNamespace(deprecation_warnings={"another-warning": False})

    _suppress_counting_only_sequence_warning(tokenizer)

    assert tokenizer.deprecation_warnings == {
        "another-warning": False,
        _SEQUENCE_LENGTH_WARNING: True,
    }


def create_service() -> DocumentChunkingService:
    return DocumentChunkingService(
        tokenizer_model="fake-tokenizer",
        maximum_tokens=100,
        tokenizer=FakeTokenizer(),
        chunker=FakeChunker(),
    )


def test_chunk_preserves_structure_and_provenance() -> None:
    service = create_service()

    chunks = service.chunk_document(
        object(),
        document_id="document-001",
        source_name="risk-management.pdf",
        document_version="v2",
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.document_id == "document-001"
    assert chunk.source_name == "risk-management.pdf"
    assert chunk.document_version == "v2"

    assert chunk.headings == [
        "Risk Management",
        "Residual Risk",
    ]
    assert chunk.page_numbers == [3]
    assert chunk.source_references == ["#/texts/7"]
    assert chunk.content_types == ["paragraph"]

    assert len(chunk.provenance) == 1
    assert chunk.provenance[0].page_number == 3
    assert chunk.provenance[0].bounding_box.left == 10.0


def test_chunk_id_is_stable() -> None:
    service = create_service()

    first = service.chunk_document(
        object(),
        document_id="document-001",
        source_name="risk-management.pdf",
        document_version="v2",
    )
    second = service.chunk_document(
        object(),
        document_id="document-001",
        source_name="risk-management.pdf",
        document_version="v2",
    )

    assert first[0].chunk_id == second[0].chunk_id


def test_different_document_changes_chunk_id() -> None:
    service = create_service()

    first = service.chunk_document(
        object(),
        document_id="document-001",
        source_name="document.pdf",
        document_version="v1",
    )
    second = service.chunk_document(
        object(),
        document_id="document-002",
        source_name="document.pdf",
        document_version="v1",
    )

    assert first[0].chunk_id != second[0].chunk_id


def test_writes_valid_jsonl(
    tmp_path: Path,
) -> None:
    service = create_service()
    destination = tmp_path / "chunks.jsonl"

    summary = service.write_document_chunks(
        object(),
        document_id="document-001",
        source_name="risk-management.pdf",
        document_version="v2",
        destination=destination,
    )

    lines = destination.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 1

    record = json.loads(lines[0])

    assert record["document_id"] == "document-001"
    assert record["page_numbers"] == [3]
    assert summary.chunk_count == 1
    assert summary.maximum_chunk_tokens <= 100


def test_rejects_oversized_chunk() -> None:
    service = DocumentChunkingService(
        tokenizer_model="fake-tokenizer",
        maximum_tokens=3,
        tokenizer=FakeTokenizer(),
        chunker=FakeChunker(),
    )

    with pytest.raises(
        DocumentChunkingError,
        match="exceeding the configured maximum",
    ):
        service.chunk_document(
            object(),
            document_id="document-001",
            source_name="document.pdf",
            document_version="v1",
        )


def test_resplits_oversized_chunk_to_enforce_limit() -> None:
    service = DocumentChunkingService(
        tokenizer_model="fake-tokenizer",
        maximum_tokens=3,
        tokenizer=FakeTokenizer(),
        chunker=SplittableFakeChunker(),
    )

    chunks = service.chunk_document(
        object(),
        document_id="document-001",
        source_name="document.pdf",
        document_version="v1",
    )

    assert len(chunks) == 2
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.token_count <= 3 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == ("one two three four five six")
    assert all(chunk.page_numbers == [3] for chunk in chunks)
