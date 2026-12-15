import argparse
from collections.abc import Sequence
from pathlib import Path

from document_ingestion.converter import (
    DocumentIngestionError,
    DocumentIngestionService,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a document into canonical Docling artifacts."
    )

    parser.add_argument("source", type=Path)
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--document-version", default="v1")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("data/parsed"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Process the document even when cached artifacts exist.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    service = DocumentIngestionService(
        output_root=arguments.output_directory
    )

    try:
        result = service.ingest(
            arguments.source,
            tenant_id=arguments.tenant_id,
            project_id=arguments.project_id,
            document_version=arguments.document_version,
            force=arguments.force,
        )
    except (DocumentIngestionError, OSError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
