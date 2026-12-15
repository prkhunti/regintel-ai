CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,

    document_id TEXT NOT NULL,
    document_version TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,

    source_name TEXT NOT NULL,

    raw_text TEXT NOT NULL,
    contextualized_text TEXT NOT NULL,
    token_count INTEGER NOT NULL,

    headings JSONB NOT NULL DEFAULT '[]'::jsonb,
    captions JSONB NOT NULL DEFAULT '[]'::jsonb,
    page_numbers INTEGER[] NOT NULL DEFAULT '{}',
    source_references JSONB NOT NULL DEFAULT '[]'::jsonb,
    content_types JSONB NOT NULL DEFAULT '[]'::jsonb,
    provenance JSONB NOT NULL DEFAULT '[]'::jsonb,

    embedding_model TEXT NOT NULL,
    embedding vector(384) NOT NULL,

    search_vector tsvector
        GENERATED ALWAYS AS (
            to_tsvector(
                'english',
                coalesce(contextualized_text, '')
            )
        ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    PRIMARY KEY (
        tenant_id,
        project_id,
        chunk_id
    ),

    CHECK (token_count >= 0),
    CHECK (jsonb_typeof(headings) = 'array'),
    CHECK (jsonb_typeof(captions) = 'array'),
    CHECK (jsonb_typeof(provenance) = 'array')
);

CREATE INDEX IF NOT EXISTS document_chunks_namespace_idx
    ON document_chunks (
        tenant_id,
        project_id,
        document_id
    );

CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS document_chunks_search_vector_gin_idx
    ON document_chunks
    USING gin (search_vector);
