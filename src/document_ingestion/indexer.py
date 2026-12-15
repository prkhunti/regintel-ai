from __future__ import annotations

from pathlib import Path
from typing import Any

from document_ingestion.chunk_loader import load_chunks_jsonl
from document_ingestion.converter import validate_identifier
from document_ingestion.embeddings import LocalEmbeddingService
from document_ingestion.models import IndexingSummary
from document_ingestion.vector_store import PgVectorChunkStore


class DocumentChunkIndexer:
    def __init__(
        self,
        *,
        embedding_service: Any,
        chunk_store: Any,
    ) -> None:
        self.embedding_service = embedding_service
        self.chunk_store = chunk_store

    def index_file(
        self,
        chunks_path: Path,
        *,
        tenant_id: str,
        project_id: str,
    ) -> IndexingSummary:
        tenant_id = validate_identifier(
            "tenant_id",
            tenant_id,
        )
        project_id = validate_identifier(
            "project_id",
            project_id,
        )

        chunks = load_chunks_jsonl(chunks_path)

        embeddings = self.embedding_service.embed_documents(
            [chunk.contextualized_text for chunk in chunks]
        )

        indexed_count = self.chunk_store.upsert_chunks(
            tenant_id=tenant_id,
            project_id=project_id,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=self.embedding_service.model_name,
        )

        return IndexingSummary(
            tenant_id=tenant_id,
            project_id=project_id,
            document_id=chunks[0].document_id,
            indexed_chunk_count=indexed_count,
            embedding_model=self.embedding_service.model_name,
            embedding_dimensions=int(embeddings.shape[1]),
        )


def create_default_indexer(
    database_url: str,
) -> DocumentChunkIndexer:
    embedding_service = LocalEmbeddingService()
    chunk_store = PgVectorChunkStore(database_url)

    chunk_store.verify_schema()

    return DocumentChunkIndexer(
        embedding_service=embedding_service,
        chunk_store=chunk_store,
    )
