from __future__ import annotations

from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from document_ingestion.document_lifecycle import (
    DocumentVersionRecord,
    DocumentVersionStatus,
    RegisterDocumentVersionRequest,
    build_document_version_id,
    ensure_transition_allowed,
)


class DocumentVersionNotFoundError(LookupError):
    pass


class DocumentVersionConflictError(RuntimeError):
    pass


class DocumentLifecycleStore:
    def __init__(
        self,
        *,
        database_url: str,
    ) -> None:
        self._pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=5,
            kwargs={"row_factory": dict_row},
        )

    def close(self) -> None:
        self._pool.close()

    def register_version(
        self,
        request: RegisterDocumentVersionRequest,
    ) -> DocumentVersionRecord:
        version_id = build_document_version_id(request)

        with self._pool.connection() as connection:
            with connection.transaction():
                connection.execute(
                    """
                    INSERT INTO document_registry (
                        tenant_id,
                        project_id,
                        logical_document_id,
                        display_name
                    )
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (
                        tenant_id,
                        project_id,
                        logical_document_id
                    )
                    DO UPDATE SET
                        display_name = EXCLUDED.display_name,
                        updated_at = now(),
                        deleted_at = NULL
                    """,
                    (
                        request.tenant_id,
                        request.project_id,
                        request.logical_document_id,
                        request.display_name,
                    ),
                )

                inserted = connection.execute(
                    """
                    INSERT INTO document_versions (
                        version_id,
                        tenant_id,
                        project_id,
                        logical_document_id,
                        source_filename,
                        source_sha256,
                        version_label,
                        parser_version,
                        chunker_version,
                        embedding_model,
                        status
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        'processing'
                    )
                    ON CONFLICT (version_id)
                    DO NOTHING
                    RETURNING version_id
                    """,
                    (
                        version_id,
                        request.tenant_id,
                        request.project_id,
                        request.logical_document_id,
                        request.source_filename,
                        request.source_sha256,
                        request.version_label,
                        request.pipeline.parser_version,
                        request.pipeline.chunker_version,
                        request.pipeline.embedding_model,
                    ),
                ).fetchone()

                if inserted:
                    self._write_event(
                        connection=connection,
                        request=request,
                        version_id=version_id,
                        event_type="version_registered",
                        details={
                            "status": "processing",
                            "source_filename": (
                                request.source_filename
                            ),
                        },
                    )

                record = self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=request.tenant_id,
                    project_id=request.project_id,
                )

        return record

    def mark_ready(
        self,
        *,
        version_id: str,
        tenant_id: str,
        project_id: str,
        actor_id: str,
    ) -> DocumentVersionRecord:
        return self._transition(
            version_id=version_id,
            tenant_id=tenant_id,
            project_id=project_id,
            actor_id=actor_id,
            target=DocumentVersionStatus.READY,
            timestamp_column="ready_at",
        )

    def mark_failed(
        self,
        *,
        version_id: str,
        tenant_id: str,
        project_id: str,
        actor_id: str,
        failure_reason: str,
    ) -> DocumentVersionRecord:
        normalized_reason = failure_reason.strip()

        if not normalized_reason:
            raise ValueError(
                "failure_reason must not be empty"
            )

        if len(normalized_reason) > 2_000:
            normalized_reason = normalized_reason[:2_000]

        with self._pool.connection() as connection:
            with connection.transaction():
                current = self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    for_update=True,
                )

                ensure_transition_allowed(
                    current=current.status,
                    target=DocumentVersionStatus.FAILED,
                )

                connection.execute(
                    """
                    UPDATE document_versions
                    SET
                        status = 'failed',
                        failure_reason = %s,
                        failed_at = now()
                    WHERE version_id = %s
                      AND tenant_id = %s
                      AND project_id = %s
                    """,
                    (
                        normalized_reason,
                        version_id,
                        tenant_id,
                        project_id,
                    ),
                )

                self._write_record_event(
                    connection=connection,
                    record=current,
                    actor_id=actor_id,
                    event_type="version_failed",
                    details={
                        "previous_status": (
                            current.status.value
                        ),
                        "failure_reason": normalized_reason,
                    },
                )

                return self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )

    def activate(
        self,
        *,
        version_id: str,
        tenant_id: str,
        project_id: str,
        actor_id: str,
    ) -> DocumentVersionRecord:
        with self._pool.connection() as connection:
            with connection.transaction():
                requested = self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    for_update=True,
                )

                ensure_transition_allowed(
                    current=requested.status,
                    target=DocumentVersionStatus.ACTIVE,
                )

                connection.execute(
                    """
                    SELECT logical_document_id
                    FROM document_registry
                    WHERE tenant_id = %s
                      AND project_id = %s
                      AND logical_document_id = %s
                    FOR UPDATE
                    """,
                    (
                        tenant_id,
                        project_id,
                        requested.logical_document_id,
                    ),
                ).fetchone()

                superseded_rows = connection.execute(
                    """
                    UPDATE document_versions
                    SET
                        status = 'superseded',
                        superseded_at = now()
                    WHERE tenant_id = %s
                      AND project_id = %s
                      AND logical_document_id = %s
                      AND status = 'active'
                      AND version_id <> %s
                    RETURNING version_id
                    """,
                    (
                        tenant_id,
                        project_id,
                        requested.logical_document_id,
                        version_id,
                    ),
                ).fetchall()

                for row in superseded_rows:
                    connection.execute(
                        """
                        INSERT INTO document_lifecycle_events (
                            tenant_id,
                            project_id,
                            logical_document_id,
                            version_id,
                            event_type,
                            actor_id,
                            details
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            tenant_id,
                            project_id,
                            requested.logical_document_id,
                            row["version_id"],
                            "version_superseded",
                            actor_id,
                            Jsonb(
                                {
                                    "superseded_by": version_id
                                }
                            ),
                        ),
                    )

                connection.execute(
                    """
                    UPDATE document_versions
                    SET
                        status = 'active',
                        activated_at = now(),
                        failure_reason = NULL
                    WHERE version_id = %s
                      AND tenant_id = %s
                      AND project_id = %s
                    """,
                    (
                        version_id,
                        tenant_id,
                        project_id,
                    ),
                )

                self._write_record_event(
                    connection=connection,
                    record=requested,
                    actor_id=actor_id,
                    event_type="version_activated",
                    details={
                        "previous_status": (
                            requested.status.value
                        ),
                        "superseded_version_ids": [
                            row["version_id"]
                            for row in superseded_rows
                        ],
                    },
                )

                return self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )

    def delete_document(
        self,
        *,
        tenant_id: str,
        project_id: str,
        logical_document_id: str,
        actor_id: str,
        reason: str,
    ) -> None:
        normalized_reason = reason.strip()

        if not normalized_reason:
            raise ValueError("reason must not be empty")

        with self._pool.connection() as connection:
            with connection.transaction():
                registry = connection.execute(
                    """
                    SELECT logical_document_id
                    FROM document_registry
                    WHERE tenant_id = %s
                      AND project_id = %s
                      AND logical_document_id = %s
                    FOR UPDATE
                    """,
                    (
                        tenant_id,
                        project_id,
                        logical_document_id,
                    ),
                ).fetchone()

                if registry is None:
                    raise DocumentVersionNotFoundError(
                        "Logical document was not found"
                    )

                version_rows = connection.execute(
                    """
                    UPDATE document_versions
                    SET
                        status = 'deleted',
                        deleted_at = now()
                    WHERE tenant_id = %s
                      AND project_id = %s
                      AND logical_document_id = %s
                      AND status <> 'deleted'
                    RETURNING version_id
                    """,
                    (
                        tenant_id,
                        project_id,
                        logical_document_id,
                    ),
                ).fetchall()

                connection.execute(
                    """
                    UPDATE document_registry
                    SET
                        deleted_at = now(),
                        updated_at = now()
                    WHERE tenant_id = %s
                      AND project_id = %s
                      AND logical_document_id = %s
                    """,
                    (
                        tenant_id,
                        project_id,
                        logical_document_id,
                    ),
                )

                for row in version_rows:
                    connection.execute(
                        """
                        INSERT INTO document_lifecycle_events (
                            tenant_id,
                            project_id,
                            logical_document_id,
                            version_id,
                            event_type,
                            actor_id,
                            details
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            tenant_id,
                            project_id,
                            logical_document_id,
                            row["version_id"],
                            "version_deleted",
                            actor_id,
                            Jsonb(
                                {"reason": normalized_reason}
                            ),
                        ),
                    )

    def _transition(
        self,
        *,
        version_id: str,
        tenant_id: str,
        project_id: str,
        actor_id: str,
        target: DocumentVersionStatus,
        timestamp_column: str,
    ) -> DocumentVersionRecord:
        allowed_timestamp_columns = {"ready_at"}

        if timestamp_column not in allowed_timestamp_columns:
            raise ValueError(
                "Unsupported lifecycle timestamp column"
            )

        with self._pool.connection() as connection:
            with connection.transaction():
                current = self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    for_update=True,
                )

                ensure_transition_allowed(
                    current=current.status,
                    target=target,
                )

                connection.execute(
                    f"""
                    UPDATE document_versions
                    SET
                        status = %s,
                        {timestamp_column} = now()
                    WHERE version_id = %s
                      AND tenant_id = %s
                      AND project_id = %s
                    """,
                    (
                        target.value,
                        version_id,
                        tenant_id,
                        project_id,
                    ),
                )

                self._write_record_event(
                    connection=connection,
                    record=current,
                    actor_id=actor_id,
                    event_type=f"version_{target.value}",
                    details={
                        "previous_status": (
                            current.status.value
                        )
                    },
                )

                return self._fetch_version(
                    connection=connection,
                    version_id=version_id,
                    tenant_id=tenant_id,
                    project_id=project_id,
                )

    @staticmethod
    def _fetch_version(
        *,
        connection: Any,
        version_id: str,
        tenant_id: str,
        project_id: str,
        for_update: bool = False,
    ) -> DocumentVersionRecord:
        locking_clause = (
            "FOR UPDATE" if for_update else ""
        )

        row = connection.execute(
            f"""
            SELECT
                version_id,
                tenant_id,
                project_id,
                logical_document_id,
                source_filename,
                source_sha256,
                version_label,
                parser_version,
                chunker_version,
                embedding_model,
                status,
                failure_reason,
                created_at,
                ready_at,
                activated_at,
                superseded_at,
                failed_at,
                deleted_at
            FROM document_versions
            WHERE version_id = %s
              AND tenant_id = %s
              AND project_id = %s
            {locking_clause}
            """,
            (
                version_id,
                tenant_id,
                project_id,
            ),
        ).fetchone()

        if row is None:
            raise DocumentVersionNotFoundError(
                f"Document version was not found: "
                f"{version_id}"
            )

        return DocumentVersionRecord.model_validate(
            row
        )

    @staticmethod
    def _write_event(
        *,
        connection: Any,
        request: RegisterDocumentVersionRequest,
        version_id: str,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO document_lifecycle_events (
                tenant_id,
                project_id,
                logical_document_id,
                version_id,
                event_type,
                actor_id,
                details
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                request.tenant_id,
                request.project_id,
                request.logical_document_id,
                version_id,
                event_type,
                request.actor_id,
                Jsonb(details),
            ),
        )

    @staticmethod
    def _write_record_event(
        *,
        connection: Any,
        record: DocumentVersionRecord,
        actor_id: str,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO document_lifecycle_events (
                tenant_id,
                project_id,
                logical_document_id,
                version_id,
                event_type,
                actor_id,
                details
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                record.tenant_id,
                record.project_id,
                record.logical_document_id,
                record.version_id,
                event_type,
                actor_id,
                Jsonb(details),
            ),
        )