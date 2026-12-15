from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from copy import copy
from pathlib import Path
from typing import Any

import semchunk
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from transformers import AutoTokenizer

from document_ingestion.manifest import atomic_write_text
from document_ingestion.models import (
    BoundingBoxRecord,
    ChunkingSummary,
    ChunkProvenance,
    DocumentChunkRecord,
)

DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MAXIMUM_TOKENS = 384
_SEQUENCE_LENGTH_WARNING = "sequence-length-is-longer-than-the-specified-maximum"


class DocumentChunkingError(RuntimeError):
    """Raised when a document cannot be chunked safely."""


def enum_value(value: Any) -> str:
    if value is None:
        return ""

    return str(getattr(value, "value", value))


def string_list(values: Any) -> list[str]:
    if not values:
        return []

    return [str(value) for value in values if value is not None and str(value).strip()]


def extract_metadata(
    chunk: Any,
) -> tuple[
    list[str],
    list[str],
    list[int],
    list[str],
    list[str],
    list[ChunkProvenance],
]:
    metadata = getattr(chunk, "meta", None)

    headings = string_list(getattr(metadata, "headings", None))
    captions = string_list(getattr(metadata, "captions", None))

    pages: set[int] = set()
    references: set[str] = set()
    content_types: set[str] = set()
    provenance_records: list[ChunkProvenance] = []
    provenance_keys: set[tuple[Any, ...]] = set()

    document_items = getattr(metadata, "doc_items", None) or []

    for item in document_items:
        self_reference = getattr(item, "self_ref", None)

        if self_reference:
            references.add(str(self_reference))

        label = enum_value(getattr(item, "label", None))

        if label:
            content_types.add(label)

        for provenance in getattr(item, "prov", None) or []:
            page_number = getattr(provenance, "page_no", None)

            if page_number is None:
                continue

            page_number = int(page_number)
            pages.add(page_number)

            bounding_box = getattr(provenance, "bbox", None)
            bounding_box_record: BoundingBoxRecord | None = None
            bounding_box_key: tuple[Any, ...] | None = None

            if bounding_box is not None:
                coordinate_origin = (
                    enum_value(
                        getattr(
                            bounding_box,
                            "coord_origin",
                            None,
                        )
                    )
                    or None
                )

                bounding_box_record = BoundingBoxRecord(
                    left=float(getattr(bounding_box, "l")),
                    top=float(getattr(bounding_box, "t")),
                    right=float(getattr(bounding_box, "r")),
                    bottom=float(getattr(bounding_box, "b")),
                    coordinate_origin=coordinate_origin,
                )

                bounding_box_key = (
                    bounding_box_record.left,
                    bounding_box_record.top,
                    bounding_box_record.right,
                    bounding_box_record.bottom,
                    bounding_box_record.coordinate_origin,
                )

            provenance_key = (
                page_number,
                bounding_box_key,
            )

            if provenance_key in provenance_keys:
                continue

            provenance_keys.add(provenance_key)
            provenance_records.append(
                ChunkProvenance(
                    page_number=page_number,
                    bounding_box=bounding_box_record,
                )
            )

    provenance_records.sort(
        key=lambda record: (
            record.page_number,
            record.bounding_box.top if record.bounding_box else 0.0,
            record.bounding_box.left if record.bounding_box else 0.0,
        )
    )

    return (
        headings,
        captions,
        sorted(pages),
        sorted(references),
        sorted(content_types),
        provenance_records,
    )


def create_stable_chunk_id(
    *,
    document_id: str,
    contextualized_text: str,
    headings: list[str],
    page_numbers: list[int],
    source_references: list[str],
) -> str:
    identity = {
        "document_id": document_id,
        "contextualized_text": contextualized_text,
        "headings": headings,
        "page_numbers": page_numbers,
        "source_references": source_references,
    }

    canonical_identity = json.dumps(
        identity,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

    return hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()


def write_chunks_jsonl(
    destination: Path,
    chunks: Iterable[DocumentChunkRecord],
) -> None:
    records = [chunk.model_dump_json() for chunk in chunks]

    content = "\n".join(records)

    if content:
        content += "\n"

    atomic_write_text(destination, content)


def replace_chunk_text(chunk: Any, text: str) -> Any:
    if hasattr(chunk, "model_copy"):
        return chunk.model_copy(update={"text": text})

    replacement = copy(chunk)
    replacement.text = text
    return replacement


def _suppress_counting_only_sequence_warning(tokenizer: Any) -> None:
    warning_state = getattr(tokenizer, "deprecation_warnings", None)

    if isinstance(warning_state, dict):
        warning_state[_SEQUENCE_LENGTH_WARNING] = True


class DocumentChunkingService:
    def __init__(
        self,
        *,
        tokenizer_model: str = DEFAULT_TOKENIZER_MODEL,
        maximum_tokens: int = DEFAULT_MAXIMUM_TOKENS,
        tokenizer: Any | None = None,
        chunker: Any | None = None,
    ) -> None:
        if maximum_tokens <= 0:
            raise ValueError("maximum_tokens must be greater than zero.")

        self.tokenizer_model = tokenizer_model
        self.maximum_tokens = maximum_tokens

        if tokenizer is None:
            huggingface_tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)

            # Docling tokenizes long source spans only to count and split them;
            # those spans are never passed to the embedding model. Final chunk
            # sizes are checked independently against ``maximum_tokens`` below.
            _suppress_counting_only_sequence_warning(huggingface_tokenizer)

            tokenizer = HuggingFaceTokenizer(
                tokenizer=huggingface_tokenizer,
                max_tokens=maximum_tokens,
            )

        self.tokenizer = tokenizer

        self.chunker = chunker or HybridChunker(
            tokenizer=self.tokenizer,
            merge_peers=True,
            repeat_table_header=True,
        )

    def _contextualize(self, chunk: Any) -> tuple[str, int]:
        contextualized_text = str(self.chunker.contextualize(chunk=chunk)).strip()
        token_count = int(self.tokenizer.count_tokens(contextualized_text))
        return contextualized_text, token_count

    def _split_chunk_to_fit(
        self,
        chunk: Any,
        *,
        source_chunk_index: int,
    ) -> list[tuple[Any, str, int]]:
        contextualized_text, token_count = self._contextualize(chunk)

        if token_count <= self.maximum_tokens:
            return [(chunk, contextualized_text, token_count)]

        metadata_only_chunk = replace_chunk_text(chunk, "")
        _, metadata_token_count = self._contextualize(metadata_only_chunk)

        if metadata_token_count > self.maximum_tokens:
            raise DocumentChunkingError(
                f"Chunk {source_chunk_index} metadata contains "
                f"{metadata_token_count} tokens, exceeding the configured "
                f"maximum of {self.maximum_tokens}."
            )

        def contextualized_token_count(text: str) -> int:
            candidate = replace_chunk_text(chunk, text)
            return self._contextualize(candidate)[1]

        split_text = semchunk.chunkerify(
            contextualized_token_count,
            chunk_size=self.maximum_tokens,
        )
        segments = split_text(str(getattr(chunk, "text", "")).strip())

        fitted_chunks: list[tuple[Any, str, int]] = []

        for segment in segments:
            fitted_chunk = replace_chunk_text(chunk, segment)
            fitted_text, fitted_token_count = self._contextualize(fitted_chunk)

            if fitted_token_count > self.maximum_tokens:
                raise DocumentChunkingError(
                    f"Chunk {source_chunk_index} contains "
                    f"{fitted_token_count} tokens after splitting, "
                    f"exceeding the configured maximum of "
                    f"{self.maximum_tokens}."
                )

            fitted_chunks.append((fitted_chunk, fitted_text, fitted_token_count))

        if not fitted_chunks:
            raise DocumentChunkingError(
                f"Chunk {source_chunk_index} could not be split into non-empty chunks."
            )

        return fitted_chunks

    def chunk_document(
        self,
        document: Any,
        *,
        document_id: str,
        source_name: str,
        document_version: str,
    ) -> list[DocumentChunkRecord]:
        records: list[DocumentChunkRecord] = []

        for source_chunk_index, chunk in enumerate(self.chunker.chunk(dl_doc=document)):
            fitted_chunks = self._split_chunk_to_fit(
                chunk,
                source_chunk_index=source_chunk_index,
            )

            for fitted_chunk, contextualized_text, token_count in fitted_chunks:
                if not contextualized_text:
                    continue

                raw_text = str(getattr(fitted_chunk, "text", "")).strip()

                (
                    headings,
                    captions,
                    page_numbers,
                    source_references,
                    content_types,
                    provenance,
                ) = extract_metadata(fitted_chunk)

                chunk_index = len(records)
                chunk_id = create_stable_chunk_id(
                    document_id=document_id,
                    contextualized_text=contextualized_text,
                    headings=headings,
                    page_numbers=page_numbers,
                    source_references=source_references,
                )

                records.append(
                    DocumentChunkRecord(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        chunk_index=chunk_index,
                        source_name=source_name,
                        document_version=document_version,
                        text=raw_text,
                        contextualized_text=contextualized_text,
                        token_count=token_count,
                        headings=headings,
                        captions=captions,
                        page_numbers=page_numbers,
                        source_references=source_references,
                        content_types=content_types,
                        provenance=provenance,
                    )
                )

        if not records:
            raise DocumentChunkingError("Docling did not produce any non-empty chunks.")

        return records

    def write_document_chunks(
        self,
        document: Any,
        *,
        document_id: str,
        source_name: str,
        document_version: str,
        destination: Path,
    ) -> ChunkingSummary:
        chunks = self.chunk_document(
            document,
            document_id=document_id,
            source_name=source_name,
            document_version=document_version,
        )

        write_chunks_jsonl(destination, chunks)

        token_counts = [chunk.token_count for chunk in chunks]

        return ChunkingSummary(
            document_id=document_id,
            chunk_count=len(chunks),
            tokenizer_model=self.tokenizer_model,
            maximum_tokens=self.maximum_tokens,
            minimum_chunk_tokens=min(token_counts),
            maximum_chunk_tokens=max(token_counts),
            average_chunk_tokens=round(
                sum(token_counts) / len(token_counts),
                2,
            ),
            output_path=str(destination),
        )
