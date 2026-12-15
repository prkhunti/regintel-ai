from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from document_ingestion.models import (
    RetrievalResult,
)
from document_ingestion.retrieval_store import (
    PgVectorHybridSearchStore,
)


SEMANTIC_SEARCH_SQL = """
WITH semantic_candidates AS MATERIALIZED (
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

    candidates.semantic_rank,
    NULL::bigint AS lexical_rank,

    candidates.semantic_similarity,
    NULL::double precision AS lexical_score,

    1.0 / (
        %(rrf_k)s
        + candidates.semantic_rank
    ) AS rrf_score

FROM semantic_candidates AS candidates

JOIN document_chunks AS chunks
    ON chunks.tenant_id = %(tenant_id)s
   AND chunks.project_id = %(project_id)s
   AND chunks.chunk_id = candidates.chunk_id

ORDER BY
    candidates.semantic_rank,
    chunks.chunk_id

LIMIT %(top_k)s
"""


LEXICAL_SEARCH_SQL = """
WITH query_input AS (
    SELECT websearch_to_tsquery(
        'english',
        %(query)s
    ) AS lexical_query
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

    NULL::bigint AS semantic_rank,
    candidates.lexical_rank,

    NULL::double precision
        AS semantic_similarity,
    candidates.lexical_score,

    1.0 / (
        %(rrf_k)s
        + candidates.lexical_rank
    ) AS rrf_score

FROM lexical_candidates AS candidates

JOIN document_chunks AS chunks
    ON chunks.tenant_id = %(tenant_id)s
   AND chunks.project_id = %(project_id)s
   AND chunks.chunk_id = candidates.chunk_id

ORDER BY
    candidates.lexical_rank,
    chunks.chunk_id

LIMIT %(top_k)s
"""


class PgVectorMultiModeSearchStore(
    PgVectorHybridSearchStore
):
    def _execute_search(
        self,
        *,
        sql: str,
        parameters: dict[str, Any],
        enable_iterative_scan: bool,
    ) -> list[RetrievalResult]:
        try:
            with psycopg.connect(
                self.database_url
            ) as connection:
                register_vector(connection)

                if enable_iterative_scan:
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
                        sql,
                        parameters,
                    )

                    rows = cursor.fetchall()
        except psycopg.Error as error:
            raise RuntimeError(
                f"Retrieval failed: {error}"
            ) from error

        return [
            RetrievalResult.model_validate(
                dict(row)
            )
            for row in rows
        ]

    def semantic_search(
        self,
        *,
        query_embedding: np.ndarray,
        tenant_id: str,
        project_id: str,
        top_k: int,
        candidate_limit: int,
        rrf_k: int,
    ) -> list[RetrievalResult]:
        return self._execute_search(
            sql=SEMANTIC_SEARCH_SQL,
            parameters={
                "embedding": np.asarray(
                    query_embedding,
                    dtype=np.float32,
                ),
                "tenant_id": tenant_id,
                "project_id": project_id,
                "top_k": top_k,
                "candidate_limit": candidate_limit,
                "rrf_k": rrf_k,
            },
            enable_iterative_scan=True,
        )

    def lexical_search(
        self,
        *,
        query: str,
        tenant_id: str,
        project_id: str,
        top_k: int,
        candidate_limit: int,
        rrf_k: int,
    ) -> list[RetrievalResult]:
        return self._execute_search(
            sql=LEXICAL_SEARCH_SQL,
            parameters={
                "query": query,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "top_k": top_k,
                "candidate_limit": candidate_limit,
                "rrf_k": rrf_k,
            },
            enable_iterative_scan=False,
        )