import json
from pathlib import Path

import pytest
from docling.datamodel.base_models import ConversionStatus

from document_ingestion.converter import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from document_ingestion.models import IngestionDisposition


class FakeDocument:
    pages = {1: object(), 2: object()}
    texts = [object(), object(), object()]
    tables = [object()]
    pictures: list[object] = []

    def export_to_dict(self) -> dict[str, object]:
        return {
            "name": "test-document",
            "texts": [{"text": "Account security policy"}],
        }

    def export_to_markdown(self) -> str:
        return "# Account security policy\n\nCards must be protected.\n"


class FakeConversionResult:
    status = ConversionStatus.SUCCESS
    document = FakeDocument()
    errors: list[object] = []


class FakeConverter:
    def __init__(self) -> None:
        self.call_count = 0

    def convert(
        self,
        source: Path,
        *,
        raises_on_error: bool,
        max_num_pages: int,
        max_file_size: int,
    ) -> FakeConversionResult:
        self.call_count += 1
        return FakeConversionResult()


def create_source(tmp_path: Path) -> Path:
    source = tmp_path / "policy.pdf"
    source.write_bytes(b"%PDF-1.4 deterministic-test-document")
    return source


def test_ingest_creates_artifacts_and_manifest(
    tmp_path: Path,
) -> None:
    source = create_source(tmp_path)
    fake_converter = FakeConverter()

    service = DocumentIngestionService(
        output_root=tmp_path / "output",
        converter=fake_converter,
    )

    result = service.ingest(
        source,
        tenant_id="tenant-001",
        project_id="project-001",
        document_version="v1",
    )

    assert result.disposition == IngestionDisposition.PROCESSED
    assert fake_converter.call_count == 1
    assert result.manifest.source_name == "policy.pdf"
    assert result.manifest.statistics.page_count == 2
    assert result.manifest.statistics.table_count == 1

    output_root = tmp_path / "output"

    json_path = output_root / result.manifest.artifacts.docling_json
    markdown_path = output_root / result.manifest.artifacts.markdown
    manifest_path = json_path.parent / "manifest.json"

    assert json_path.is_file()
    assert markdown_path.is_file()
    assert manifest_path.is_file()

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))

    assert parsed_json["name"] == "test-document"
    assert "Account security policy" in markdown_path.read_text(
        encoding="utf-8"
    )


def test_second_ingestion_uses_cached_artifacts(
    tmp_path: Path,
) -> None:
    source = create_source(tmp_path)
    fake_converter = FakeConverter()

    service = DocumentIngestionService(
        output_root=tmp_path / "output",
        converter=fake_converter,
    )

    first_result = service.ingest(
        source,
        tenant_id="tenant-001",
        project_id="project-001",
        document_version="v1",
    )
    second_result = service.ingest(
        source,
        tenant_id="tenant-001",
        project_id="project-001",
        document_version="v1",
    )

    assert first_result.disposition == IngestionDisposition.PROCESSED
    assert second_result.disposition == IngestionDisposition.CACHED
    assert fake_converter.call_count == 1

    assert (
        first_result.manifest.document_id
        == second_result.manifest.document_id
    )


def test_changed_content_creates_new_document_identity(
    tmp_path: Path,
) -> None:
    source = create_source(tmp_path)
    fake_converter = FakeConverter()

    service = DocumentIngestionService(
        output_root=tmp_path / "output",
        converter=fake_converter,
    )

    first_result = service.ingest(
        source,
        tenant_id="tenant-001",
        project_id="project-001",
        document_version="v1",
    )

    source.write_bytes(b"%PDF-1.4 changed-document")

    second_result = service.ingest(
        source,
        tenant_id="tenant-001",
        project_id="project-001",
        document_version="v1",
    )

    assert (
        first_result.manifest.document_id
        != second_result.manifest.document_id
    )
    assert fake_converter.call_count == 2


@pytest.mark.parametrize(
    "identifier",
    [
        "../another-tenant",
        "tenant/../../secret",
        "/absolute-path",
        "contains spaces",
        "",
    ],
)
def test_rejects_unsafe_tenant_identifiers(
    tmp_path: Path,
    identifier: str,
) -> None:
    source = create_source(tmp_path)

    service = DocumentIngestionService(
        output_root=tmp_path / "output",
        converter=FakeConverter(),
    )

    with pytest.raises(DocumentIngestionError):
        service.ingest(
            source,
            tenant_id=identifier,
            project_id="project-001",
            document_version="v1",
        )


def test_rejects_unsupported_file_type(
    tmp_path: Path,
) -> None:
    source = tmp_path / "payload.exe"
    source.write_bytes(b"not-a-document")

    service = DocumentIngestionService(
        output_root=tmp_path / "output",
        converter=FakeConverter(),
    )

    with pytest.raises(
        DocumentIngestionError,
        match="Unsupported document type",
    ):
        service.ingest(
            source,
            tenant_id="tenant-001",
            project_id="project-001",
            document_version="v1",
        )