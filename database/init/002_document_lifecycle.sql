CREATE TABLE IF NOT EXISTS document_registry (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    logical_document_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at TIMESTAMPTZ,

    PRIMARY KEY (
        tenant_id,
        project_id,
        logical_document_id
    )
);

CREATE TABLE IF NOT EXISTS document_versions (
    version_id TEXT PRIMARY KEY,

    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    logical_document_id TEXT NOT NULL,

    source_filename TEXT NOT NULL,
    source_sha256 CHAR(64) NOT NULL,
    version_label TEXT,

    parser_version TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'processing',
    failure_reason TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    ready_at TIMESTAMPTZ,
    activated_at TIMESTAMPTZ,
    superseded_at TIMESTAMPTZ,
    failed_at TIMESTAMPTZ,
    deleted_at TIMESTAMPTZ,

    CONSTRAINT document_versions_status_check
        CHECK (
            status IN (
                'processing',
                'ready',
                'active',
                'superseded',
                'failed',
                'deleted'
            )
        ),

    CONSTRAINT document_versions_registry_fk
        FOREIGN KEY (
            tenant_id,
            project_id,
            logical_document_id
        )
        REFERENCES document_registry (
            tenant_id,
            project_id,
            logical_document_id
        )
        ON DELETE RESTRICT,

    CONSTRAINT document_versions_processing_identity_unique
        UNIQUE (
            tenant_id,
            project_id,
            logical_document_id,
            source_sha256,
            parser_version,
            chunker_version,
            embedding_model
        )
);

CREATE UNIQUE INDEX IF NOT EXISTS
    one_active_version_per_logical_document
ON document_versions (
    tenant_id,
    project_id,
    logical_document_id
)
WHERE status = 'active';

CREATE INDEX IF NOT EXISTS
    document_versions_scope_status_idx
ON document_versions (
    tenant_id,
    project_id,
    status
);

CREATE TABLE IF NOT EXISTS document_lifecycle_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    logical_document_id TEXT NOT NULL,
    version_id TEXT,

    event_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT document_lifecycle_events_version_fk
        FOREIGN KEY (version_id)
        REFERENCES document_versions (version_id)
        ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS
    document_lifecycle_events_document_idx
ON document_lifecycle_events (
    tenant_id,
    project_id,
    logical_document_id,
    created_at
);

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS document_version_id TEXT;

CREATE INDEX IF NOT EXISTS
    document_chunks_version_id_idx
ON document_chunks (document_version_id);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname =
            'document_chunks_document_version_fk'
    ) THEN
        ALTER TABLE document_chunks
            ADD CONSTRAINT
                document_chunks_document_version_fk
            FOREIGN KEY (document_version_id)
            REFERENCES document_versions (version_id)
            ON DELETE RESTRICT;
    END IF;
END
$$;