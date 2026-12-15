from __future__ import annotations

from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg.types.json import Jsonb

import document_ingestion.vector_store as vector_store
from document_ingestion.models import ChunkProvenance, DocumentChunkRecord
from document_ingestion.vector_store import PgVectorChunkStore, VectorStoreError


class FakeResult:
    def __init__(self, row: tuple[object, ...] | None) -> None:
        self.row = row

    def fetchone(self) -> tuple[object, ...] | None:
        return self.row


class FakeCursor:
    def __init__(self) -> None:
        self.executions: list[tuple[str, list[dict[str, object]]]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def executemany(
        self,
        statement: str,
        parameters: list[dict[str, object]],
    ) -> None:
        self.executions.append((statement, parameters))


class FakeConnection:
    def __init__(
        self,
        *,
        extension: tuple[object, ...] | None = ("0.8.6",),
        table: tuple[object, ...] | None = ("document_chunks",),
    ) -> None:
        self.results = [FakeResult(extension), FakeResult(table)]
        self.cursor_instance = FakeCursor()

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, statement: str) -> FakeResult:
        return self.results.pop(0)

    def cursor(self) -> FakeCursor:
        return self.cursor_instance


def create_chunk() -> DocumentChunkRecord:
    return DocumentChunkRecord(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        source_name="document.pdf",
        document_version="v1",
        text="Raw text",
        contextualized_text="Heading\nRaw text",
        token_count=4,
        headings=["Heading"],
        captions=["Caption"],
        page_numbers=[1],
        source_references=["#/texts/1"],
        content_types=["paragraph"],
        provenance=[ChunkProvenance(page_number=1)],
    )


def test_rejects_empty_database_url() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        PgVectorChunkStore("")


def test_verifies_vector_extension_and_table(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(vector_store.psycopg, "connect", lambda _: connection)

    PgVectorChunkStore("postgresql://database").verify_schema()

    assert connection.results == []


@pytest.mark.parametrize(
    ("extension", "table", "message"),
    [
        (None, ("document_chunks",), "vector extension is missing"),
        (("0.8.6",), (None,), "document_chunks table is missing"),
    ],
)
def test_rejects_incomplete_schema(
    monkeypatch: pytest.MonkeyPatch,
    extension: tuple[object, ...] | None,
    table: tuple[object, ...] | None,
    message: str,
) -> None:
    connection = FakeConnection(extension=extension, table=table)
    monkeypatch.setattr(vector_store.psycopg, "connect", lambda _: connection)

    with pytest.raises(VectorStoreError, match=message):
        PgVectorChunkStore("postgresql://database").verify_schema()


def test_upserts_chunk_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = FakeConnection()
    registrations: list[Any] = []
    monkeypatch.setattr(vector_store.psycopg, "connect", lambda _: connection)
    monkeypatch.setattr(vector_store, "register_vector", registrations.append)

    count = PgVectorChunkStore("postgresql://database").upsert_chunks(
        tenant_id="tenant-001",
        project_id="project-001",
        chunks=[create_chunk()],
        embeddings=np.array([[1.0, 2.0]], dtype=np.float64),
        embedding_model="embedding-model",
    )

    assert count == 1
    assert registrations == [connection]

    statement, parameters = connection.cursor_instance.executions[0]
    parameter = parameters[0]

    assert "ON CONFLICT" in statement
    assert parameter["tenant_id"] == "tenant-001"
    assert parameter["raw_text"] == "Raw text"
    assert isinstance(parameter["headings"], Jsonb)
    assert isinstance(parameter["provenance"], Jsonb)
    assert parameter["embedding_model"] == "embedding-model"
    assert parameter["embedding"].dtype == np.float32


def test_rejects_chunk_embedding_count_mismatch() -> None:
    store = PgVectorChunkStore("postgresql://database")

    with pytest.raises(VectorStoreError, match="counts differ"):
        store.upsert_chunks(
            tenant_id="tenant-001",
            project_id="project-001",
            chunks=[create_chunk()],
            embeddings=np.empty((0, 2), dtype=np.float32),
            embedding_model="embedding-model",
        )


def test_wraps_database_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_connection(_: str) -> None:
        raise psycopg.OperationalError("connection failed")

    monkeypatch.setattr(vector_store.psycopg, "connect", fail_connection)

    with pytest.raises(VectorStoreError, match="readiness check failed"):
        PgVectorChunkStore("postgresql://database").verify_schema()
