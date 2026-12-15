from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from document_ingestion.models import DocumentChunkRecord


class ChunkLoadingError(RuntimeError):
    """Raised when chunk JSONL cannot be validated."""


def load_chunks_jsonl(
    source: Path,
) -> list[DocumentChunkRecord]:
    source = source.expanduser().resolve(strict=True)

    if not source.is_file():
        raise ChunkLoadingError(f"Chunk source is not a file: {source}")

    records: list[DocumentChunkRecord] = []
    chunk_ids: set[str] = set()

    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            record = DocumentChunkRecord.model_validate_json(line)
        except ValidationError as error:
            raise ChunkLoadingError(f"Invalid chunk at line {line_number}: {error}") from error

        if record.chunk_id in chunk_ids:
            raise ChunkLoadingError(f"Duplicate chunk ID at line {line_number}: {record.chunk_id}")

        chunk_ids.add(record.chunk_id)
        records.append(record)

    if not records:
        raise ChunkLoadingError("The chunks file contains no records.")

    document_ids = {record.document_id for record in records}

    if len(document_ids) != 1:
        raise ChunkLoadingError("One chunks file must contain exactly one document.")

    return records
