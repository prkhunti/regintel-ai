"""Persistence model for a regulatory assessment project."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import JSON, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from packages.schemas.common import ProjectStatus

from .base import Base, TimestampMixin, new_uuid

if TYPE_CHECKING:
    from .document import Document
    from .query import Query


class Project(Base, TimestampMixin):
    """One manufacturer submission and its isolated assessment workspace."""

    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    manufacturer: Mapped[str] = mapped_column(String(256), nullable=False)
    device_name: Mapped[str] = mapped_column(String(256), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=ProjectStatus.ACTIVE)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, nullable=False, default=dict)
    selected_assessment_modules: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    documents: Mapped[list[Document]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    queries: Mapped[list[Query]] = relationship(back_populates="project")
