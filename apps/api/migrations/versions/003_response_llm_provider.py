"""Record the LLM provider used for each generated response.

Revision ID: 003
Revises: 002
Create Date: 2026-07-26
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "003"
down_revision: str | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "responses",
        sa.Column(
            "llm_provider",
            sa.String(length=64),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.alter_column("responses", "llm_provider", server_default=None)
    op.alter_column(
        "responses",
        "model_name",
        existing_type=sa.String(length=128),
        type_=sa.String(length=256),
        existing_nullable=False,
    )
    op.add_column(
        "eval_runs",
        sa.Column(
            "llm_provider",
            sa.String(length=64),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.alter_column("eval_runs", "llm_provider", server_default=None)
    op.alter_column(
        "eval_runs",
        "model_name",
        existing_type=sa.String(length=128),
        type_=sa.String(length=256),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "eval_runs",
        "model_name",
        existing_type=sa.String(length=256),
        type_=sa.String(length=128),
        existing_nullable=False,
    )
    op.drop_column("eval_runs", "llm_provider")
    op.alter_column(
        "responses",
        "model_name",
        existing_type=sa.String(length=256),
        type_=sa.String(length=128),
        existing_nullable=False,
    )
    op.drop_column("responses", "llm_provider")
