"""Add project-scoped assessment workspaces and retrieval isolation.

Revision ID: 004
Revises: 003
Create Date: 2026-09-08
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "004"
down_revision: str | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LEGACY_PROJECT_ID = "00000000-0000-0000-0000-000000000001"


def upgrade() -> None:
    op.create_table(
        "projects",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("manufacturer", sa.String(256), nullable=False),
        sa.Column("device_name", sa.String(256), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("metadata", postgresql.JSON, nullable=False, server_default="{}"),
        sa.Column(
            "selected_assessment_modules",
            postgresql.JSON,
            nullable=False,
            server_default="[]",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_projects_status", "projects", ["status"])
    op.create_index("ix_projects_created_at", "projects", ["created_at"])

    # Preserve pre-project records in an explicit compatibility workspace.
    op.execute(
        sa.text(
            """
            INSERT INTO projects (
                id, name, manufacturer, device_name, status, metadata,
                selected_assessment_modules, created_at, updated_at
            ) VALUES (
                CAST(:project_id AS uuid), 'Legacy workspace', 'Unknown', 'Unknown',
                'active', '{}', '[]', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
            )
            """
        ).bindparams(project_id=_LEGACY_PROJECT_ID)
    )

    op.add_column("documents", sa.Column("project_id", postgresql.UUID(as_uuid=True)))
    op.create_foreign_key(
        "fk_documents_project_id_projects",
        "documents",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.execute(
        sa.text("UPDATE documents SET project_id = CAST(:project_id AS uuid)").bindparams(
            project_id=_LEGACY_PROJECT_ID
        )
    )
    op.alter_column("documents", "project_id", nullable=False)
    op.create_index("ix_documents_project_id", "documents", ["project_id"])
    op.drop_constraint("documents_checksum_key", "documents", type_="unique")
    op.create_unique_constraint(
        "uq_documents_project_checksum", "documents", ["project_id", "checksum"]
    )

    op.add_column("queries", sa.Column("project_id", postgresql.UUID(as_uuid=True)))
    op.create_foreign_key(
        "fk_queries_project_id_projects",
        "queries",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.execute(
        sa.text("UPDATE queries SET project_id = CAST(:project_id AS uuid)").bindparams(
            project_id=_LEGACY_PROJECT_ID
        )
    )
    op.alter_column("queries", "project_id", nullable=False)
    op.create_index("ix_queries_project_id", "queries", ["project_id"])

    op.add_column(
        "audit_events",
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_audit_events_project_id_projects",
        "audit_events",
        "projects",
        ["project_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.execute(
        """
        UPDATE audit_events AS event
        SET project_id = document.project_id
        FROM documents AS document
        WHERE event.resource_type = 'document'
          AND event.resource_id = document.id
        """
    )
    op.create_index("ix_audit_events_project_id", "audit_events", ["project_id"])


def downgrade() -> None:
    op.drop_index("ix_audit_events_project_id", table_name="audit_events")
    op.drop_constraint("fk_audit_events_project_id_projects", "audit_events", type_="foreignkey")
    op.drop_column("audit_events", "project_id")

    op.drop_index("ix_queries_project_id", table_name="queries")
    op.drop_constraint("fk_queries_project_id_projects", "queries", type_="foreignkey")
    op.drop_column("queries", "project_id")

    op.drop_constraint("uq_documents_project_checksum", "documents", type_="unique")
    op.create_unique_constraint("documents_checksum_key", "documents", ["checksum"])
    op.drop_index("ix_documents_project_id", table_name="documents")
    op.drop_constraint("fk_documents_project_id_projects", "documents", type_="foreignkey")
    op.drop_column("documents", "project_id")

    op.drop_index("ix_projects_created_at", table_name="projects")
    op.drop_index("ix_projects_status", table_name="projects")
    op.drop_table("projects")
