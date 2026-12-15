from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from document_ingestion.models import DocumentChunkRecord

UPSERT_CHUNK_SQL = """
INSERT INTO document_chunks (
    tenant_id,
    project_id,
    document_id,
    document_version,
    chunk_id,
    chunk_index,
    source_name,
    raw_text,
    contextualized_text,
    token_count,
    headings,
    captions,
    page_numbers,
    source_references,
    content_types,
    provenance,
    embedding_model,
    embedding
)
VALUES (
    %(tenant_id)s,
    %(project_id)s,
    %(document_id)s,
    %(document_version)s,
    %(chunk_id)s,
    %(chunk_index)s,
    %(source_name)s,
    %(raw_text)s,
    %(contextualized_text)s,
    %(token_count)s,
    %(headings)s,
    %(captions)s,
    %(page_numbers)s,
    %(source_references)s,
    %(content_types)s,
    %(provenance)s,
    %(embedding_model)s,
    %(embedding)s
)
ON CONFLICT (
    tenant_id,
    project_id,
    chunk_id
)
DO UPDATE SET
    document_id = EXCLUDED.document_id,
    document_version = EXCLUDED.document_version,
    chunk_index = EXCLUDED.chunk_index,
    source_name = EXCLUDED.source_name,
    raw_text = EXCLUDED.raw_text,
    contextualized_text = EXCLUDED.contextualized_text,
    token_count = EXCLUDED.token_count,
    headings = EXCLUDED.headings,
    captions = EXCLUDED.captions,
    page_numbers = EXCLUDED.page_numbers,
    source_references = EXCLUDED.source_references,
    content_types = EXCLUDED.content_types,
    provenance = EXCLUDED.provenance,
    embedding_model = EXCLUDED.embedding_model,
    embedding = EXCLUDED.embedding,
    updated_at = now()
"""


class VectorStoreError(RuntimeError):
    """Raised when vector persistence fails."""


class PgVectorChunkStore:
    def __init__(
        self,
        database_url: str,
    ) -> None:
        if not database_url:
            raise ValueError("database_url must not be empty.")

        self.database_url = database_url

    def verify_schema(self) -> None:
        try:
            with psycopg.connect(self.database_url) as connection:
                extension = connection.execute(
                    """
                    SELECT extversion
                    FROM pg_extension
                    WHERE extname = 'vector'
                    """
                ).fetchone()

                table = connection.execute(
                    """
                    SELECT to_regclass(
                        'public.document_chunks'
                    )
                    """
                ).fetchone()

                if extension is None:
                    raise VectorStoreError("The vector extension is missing.")

                if table is None or table[0] is None:
                    raise VectorStoreError("The document_chunks table is missing.")
        except psycopg.Error as error:
            raise VectorStoreError(f"Database readiness check failed: {error}") from error

    def upsert_chunks(
        self,
        *,
        tenant_id: str,
        project_id: str,
        chunks: Sequence[DocumentChunkRecord],
        embeddings: np.ndarray,
        embedding_model: str,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding counts differ.")

        parameters: list[dict[str, object]] = []

        for chunk, embedding in zip(
            chunks,
            embeddings,
            strict=True,
        ):
            parameters.append(
                {
                    "tenant_id": tenant_id,
                    "project_id": project_id,
                    "document_id": chunk.document_id,
                    "document_version": (chunk.document_version),
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "source_name": chunk.source_name,
                    "raw_text": chunk.text,
                    "contextualized_text": (chunk.contextualized_text),
                    "token_count": chunk.token_count,
                    "headings": Jsonb(chunk.headings),
                    "captions": Jsonb(chunk.captions),
                    "page_numbers": chunk.page_numbers,
                    "source_references": Jsonb(chunk.source_references),
                    "content_types": Jsonb(chunk.content_types),
                    "provenance": Jsonb(
                        [item.model_dump(mode="json") for item in chunk.provenance]
                    ),
                    "embedding_model": embedding_model,
                    "embedding": np.asarray(
                        embedding,
                        dtype=np.float32,
                    ),
                }
            )

        try:
            with psycopg.connect(self.database_url) as connection:
                register_vector(connection)

                with connection.cursor() as cursor:
                    cursor.executemany(
                        UPSERT_CHUNK_SQL,
                        parameters,
                    )
        except psycopg.Error as error:
            raise VectorStoreError(f"Chunk upsert failed: {error}") from error

        return len(parameters)
