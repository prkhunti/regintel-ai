from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import document_ingestion.index_cli as index_cli
from document_ingestion.models import IndexingSummary
from document_ingestion.vector_store import VectorStoreError


class FakeIndexer:
    def __init__(self) -> None:
        self.arguments: dict[str, Any] = {}

    def index_file(self, chunks: Path, **kwargs: Any) -> IndexingSummary:
        self.arguments = {"chunks": chunks, **kwargs}
        return IndexingSummary(
            tenant_id=kwargs["tenant_id"],
            project_id=kwargs["project_id"],
            document_id="document-001",
            indexed_chunk_count=2,
            embedding_model="fake-embedding-model",
            embedding_dimensions=384,
        )


def test_indexes_chunks_from_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    indexer = FakeIndexer()
    database_urls: list[str] = []

    def create_indexer(database_url: str) -> FakeIndexer:
        database_urls.append(database_url)
        return indexer

    monkeypatch.setattr(index_cli, "create_default_indexer", create_indexer)

    exit_code = index_cli.main(
        [
            "chunks.jsonl",
            "--tenant-id",
            "tenant-001",
            "--project-id",
            "project-001",
            "--database-url",
            "postgresql://database",
        ]
    )

    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert database_urls == ["postgresql://database"]
    assert indexer.arguments == {
        "chunks": Path("chunks.jsonl"),
        "tenant_id": "tenant-001",
        "project_id": "project-001",
    }
    assert output["indexed_chunk_count"] == 2


def test_uses_database_url_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_urls: list[str] = []
    monkeypatch.setenv("DATABASE_URL", "postgresql://environment")
    monkeypatch.setattr(
        index_cli,
        "create_default_indexer",
        lambda database_url: database_urls.append(database_url) or FakeIndexer(),
    )

    assert (
        index_cli.main(
            [
                "chunks.jsonl",
                "--tenant-id",
                "tenant-001",
                "--project-id",
                "project-001",
            ]
        )
        == 0
    )
    assert database_urls == ["postgresql://environment"]


def test_requires_database_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        index_cli.main(
            [
                "chunks.jsonl",
                "--tenant-id",
                "tenant-001",
                "--project-id",
                "project-001",
            ]
        )

    assert exit_info.value.code == 2
    assert "DATABASE_URL or --database-url is required" in capsys.readouterr().err


def test_reports_indexing_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_indexer(_: str) -> None:
        raise VectorStoreError("database unavailable")

    monkeypatch.setattr(index_cli, "create_default_indexer", fail_indexer)

    with pytest.raises(SystemExit) as exit_info:
        index_cli.main(
            [
                "chunks.jsonl",
                "--tenant-id",
                "tenant-001",
                "--project-id",
                "project-001",
                "--database-url",
                "postgresql://database",
            ]
        )

    assert exit_info.value.code == 1
    assert "Indexing failed: database unavailable" in capsys.readouterr().err
