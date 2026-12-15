import hashlib
import json
import re
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import ConversionStatus
from docling.document_converter import DocumentConverter

from document_ingestion.manifest import (
    atomic_write_text,
    load_manifest,
    save_manifest,
)
from document_ingestion.models import (
    ArtifactPaths,
    DocumentStatistics,
    IngestionDisposition,
    IngestionManifest,
    IngestionResult,
)

SAFE_IDENTIFIER_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
)

SUPPORTED_SUFFIXES = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    ".html",
    ".htm",
    ".md",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
}


class DocumentIngestionError(RuntimeError):
    """Raised when a document cannot be safely ingested."""


def calculate_sha256(source: Path) -> str:
    digest = hashlib.sha256()

    with source.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def validate_identifier(name: str, value: str) -> str:
    if not SAFE_IDENTIFIER_PATTERN.fullmatch(value):
        raise DocumentIngestionError(
            f"{name} must begin with an alphanumeric character and "
            "contain only letters, numbers, dots, underscores or hyphens."
        )

    return value


def conversion_warnings(conversion_result: Any) -> list[str]:
    warnings: list[str] = []

    for error in getattr(conversion_result, "errors", []):
        message = getattr(error, "error_message", None)

        if message:
            warnings.append(str(message))

    return warnings


class DocumentIngestionService:
    def __init__(
        self,
        output_root: Path,
        *,
        converter: Any | None = None,
        max_file_size_bytes: int = 50 * 1024 * 1024,
        max_page_count: int = 500,
    ) -> None:
        self.output_root = output_root.resolve()
        self.max_file_size_bytes = max_file_size_bytes
        self.max_page_count = max_page_count
        self.converter = converter or DocumentConverter()

    def ingest(
        self,
        source: Path,
        *,
        tenant_id: str,
        project_id: str,
        document_version: str,
        force: bool = False,
    ) -> IngestionResult:
        tenant_id = validate_identifier("tenant_id", tenant_id)
        project_id = validate_identifier("project_id", project_id)
        document_version = validate_identifier(
            "document_version",
            document_version,
        )

        source = source.expanduser().resolve(strict=True)

        if not source.is_file():
            raise DocumentIngestionError(
                f"Source is not a file: {source}"
            )

        source_suffix = source.suffix.lower()

        if source_suffix not in SUPPORTED_SUFFIXES:
            raise DocumentIngestionError(
                f"Unsupported document type: {source_suffix or '<none>'}"
            )

        source_size = source.stat().st_size

        if source_size == 0:
            raise DocumentIngestionError("The source document is empty.")

        if source_size > self.max_file_size_bytes:
            raise DocumentIngestionError(
                f"Document is {source_size} bytes; maximum allowed size "
                f"is {self.max_file_size_bytes} bytes."
            )

        source_sha256 = calculate_sha256(source)
        document_id = source_sha256

        artifact_directory = (
            self.output_root
            / "tenants"
            / tenant_id
            / "projects"
            / project_id
            / "documents"
            / document_version
            / document_id
        )

        docling_json_path = artifact_directory / "document.json"
        markdown_path = artifact_directory / "document.md"
        manifest_path = artifact_directory / "manifest.json"

        if (
            not force
            and manifest_path.is_file()
            and docling_json_path.is_file()
            and markdown_path.is_file()
        ):
            return IngestionResult(
                disposition=IngestionDisposition.CACHED,
                manifest=load_manifest(manifest_path),
            )

        started_at = time.perf_counter()

        conversion_result = self.converter.convert(
            source,
            raises_on_error=False,
            max_num_pages=self.max_page_count,
            max_file_size=self.max_file_size_bytes,
        )

        duration_ms = round(
            (time.perf_counter() - started_at) * 1000
        )

        successful_statuses = {
            ConversionStatus.SUCCESS,
            ConversionStatus.PARTIAL_SUCCESS,
        }

        if conversion_result.status not in successful_statuses:
            details = conversion_warnings(conversion_result)
            explanation = "; ".join(details) or "No details supplied."

            raise DocumentIngestionError(
                f"Docling conversion failed with status "
                f"{conversion_result.status.value}: {explanation}"
            )

        document = conversion_result.document

        docling_json = json.dumps(
            document.export_to_dict(),
            indent=2,
            ensure_ascii=False,
        )
        markdown = document.export_to_markdown()

        if not markdown.strip():
            raise DocumentIngestionError(
                "Docling produced an empty Markdown document."
            )

        atomic_write_text(docling_json_path, docling_json)
        atomic_write_text(markdown_path, markdown)

        statistics = DocumentStatistics(
            page_count=len(getattr(document, "pages", {})),
            text_item_count=len(getattr(document, "texts", [])),
            table_count=len(getattr(document, "tables", [])),
            picture_count=len(getattr(document, "pictures", [])),
        )

        manifest = IngestionManifest(
            tenant_id=tenant_id,
            project_id=project_id,
            document_version=document_version,
            document_id=document_id,
            source_name=source.name,
            source_suffix=source_suffix,
            source_size_bytes=source_size,
            source_sha256=source_sha256,
            parser_version=version("docling"),
            conversion_status=conversion_result.status.value,
            conversion_duration_ms=duration_ms,
            created_at=datetime.now(UTC),
            artifacts=ArtifactPaths(
                docling_json=str(
                    docling_json_path.relative_to(self.output_root)
                ),
                markdown=str(
                    markdown_path.relative_to(self.output_root)
                ),
            ),
            statistics=statistics,
            warnings=conversion_warnings(conversion_result),
        )

        # The manifest is deliberately written after both artifacts.
        save_manifest(manifest_path, manifest)

        return IngestionResult(
            disposition=IngestionDisposition.PROCESSED,
            manifest=manifest,
        )
