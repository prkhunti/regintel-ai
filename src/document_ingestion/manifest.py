from pathlib import Path
from uuid import uuid4

from document_ingestion.models import IngestionManifest


def atomic_write_text(
    destination: Path,
    content: str,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = destination.with_name(
        f"{destination.name}.tmp-{uuid4().hex}"
    )

    try:
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def save_manifest(
    destination: Path,
    manifest: IngestionManifest,
) -> None:
    atomic_write_text(
        destination=destination,
        content=manifest.model_dump_json(indent=2),
    )


def load_manifest(source: Path) -> IngestionManifest:
    return IngestionManifest.model_validate_json(
        source.read_text(encoding="utf-8")
    )