from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from document_ingestion.models import (
    RetrievalResult,
)


HYBRID_SEARCH_SQL = """
WITH query_input AS (
    SELECT websearch_to_tsquery(
        'english',
        %(query)s
    ) AS lexical_query
),
semantic_candidates AS MATERIALIZED (
    SELECT
        chunk_id,
        1.0 - (
            embedding <=> %(embedding)s
        ) AS semantic_similarity,
        rank() OVER (
            ORDER BY embedding <=> %(embedding)s
        ) AS semantic_rank
    FROM document_chunks
    WHERE tenant_id = %(tenant_id)s
      AND project_id = %(project_id)s
    ORDER BY embedding <=> %(embedding)s
    LIMIT %(candidate_limit)s
),
lexical_candidates AS MATERIALIZED (
    SELECT
        chunks.chunk_id,
        ts_rank_cd(
            chunks.search_vector,
            query_input.lexical_query
        ) AS lexical_score,
        rank() OVER (
            ORDER BY ts_rank_cd(
                chunks.search_vector,
                query_input.lexical_query
            ) DESC
        ) AS lexical_rank
    FROM document_chunks AS chunks
    CROSS JOIN query_input
    WHERE chunks.tenant_id = %(tenant_id)s
      AND chunks.project_id = %(project_id)s
      AND chunks.search_vector
          @@ query_input.lexical_query
    ORDER BY lexical_score DESC
    LIMIT %(candidate_limit)s
),
fused_candidates AS (
    SELECT
        coalesce(
            semantic_candidates.chunk_id,
            lexical_candidates.chunk_id
        ) AS chunk_id,

        semantic_candidates.semantic_rank,
        lexical_candidates.lexical_rank,

        semantic_candidates.semantic_similarity,
        lexical_candidates.lexical_score,

        coalesce(
            1.0 / (
                %(rrf_k)s
                + semantic_candidates.semantic_rank
            ),
            0.0
        )
        +
        coalesce(
            1.0 / (
                %(rrf_k)s
                + lexical_candidates.lexical_rank
            ),
            0.0
        ) AS rrf_score

    FROM semantic_candidates
    FULL OUTER JOIN lexical_candidates
        ON semantic_candidates.chunk_id
           = lexical_candidates.chunk_id
)
SELECT
    chunks.chunk_id,
    chunks.document_id,
    chunks.document_version,
    chunks.chunk_index,
    chunks.source_name,

    chunks.raw_text AS text,
    chunks.contextualized_text,

    chunks.headings,
    chunks.captions,
    chunks.page_numbers,
    chunks.source_references,
    chunks.content_types,
    chunks.provenance,

    fused.semantic_rank,
    fused.lexical_rank,
    fused.semantic_similarity,
    fused.lexical_score,
    fused.rrf_score

FROM fused_candidates AS fused
JOIN document_chunks AS chunks
    ON chunks.tenant_id = %(tenant_id)s
   AND chunks.project_id = %(project_id)s
   AND chunks.chunk_id = fused.chunk_id

ORDER BY
    fused.rrf_score DESC,
    fused.semantic_rank NULLS LAST,
    fused.lexical_rank NULLS LAST,
    chunks.chunk_id

LIMIT %(top_k)s
"""


class HybridSearchStoreError(RuntimeError):
    """Raised when hybrid retrieval fails."""


class PgVectorHybridSearchStore:
    def __init__(
        self,
        database_url: str,
    ) -> None:
        if not database_url:
            raise ValueError(
                "database_url must not be empty."
            )

        self.database_url = database_url

    def hybrid_search(
        self,
        *,
        query: str,
        query_embedding: np.ndarray,
        tenant_id: str,
        project_id: str,
        top_k: int,
        candidate_limit: int,
        rrf_k: int,
    ) -> list[RetrievalResult]:
        parameters: dict[str, Any] = {
            "query": query,
            "embedding": np.asarray(
                query_embedding,
                dtype=np.float32,
            ),
            "tenant_id": tenant_id,
            "project_id": project_id,
            "top_k": top_k,
            "candidate_limit": candidate_limit,
            "rrf_k": rrf_k,
        }

        try:
            with psycopg.connect(
                self.database_url
            ) as connection:
                register_vector(connection)

                # Important when approximate vector
                # search is combined with tenant filters.
                connection.execute(
                    """
                    SET LOCAL hnsw.iterative_scan
                    = 'strict_order'
                    """
                )

                with connection.cursor(
                    row_factory=dict_row
                ) as cursor:
                    cursor.execute(
                        HYBRID_SEARCH_SQL,
                        parameters,
                    )

                    rows = cursor.fetchall()
        except psycopg.Error as error:
            raise HybridSearchStoreError(
                f"Hybrid retrieval failed: {error}"
            ) from error

        return [
            RetrievalResult.model_validate(
                dict(row)
            )
            for row in rows
        ]