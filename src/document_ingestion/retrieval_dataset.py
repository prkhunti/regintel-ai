from pathlib import Path

from pydantic import ValidationError

from document_ingestion.models import (
    RetrievalEvaluationCase,
)


class RetrievalDatasetError(RuntimeError):
    """Raised when a retrieval dataset is invalid."""


def load_retrieval_dataset(
    source: Path,
) -> list[RetrievalEvaluationCase]:
    source = source.expanduser().resolve(strict=True)

    cases: list[RetrievalEvaluationCase] = []
    case_ids: set[str] = set()

    for line_number, line in enumerate(
        source.read_text(
            encoding="utf-8"
        ).splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            case = (
                RetrievalEvaluationCase
                .model_validate_json(line)
            )
        except ValidationError as error:
            raise RetrievalDatasetError(
                f"Invalid evaluation case at "
                f"line {line_number}: {error}"
            ) from error

        if case.case_id in case_ids:
            raise RetrievalDatasetError(
                f"Duplicate case_id at line "
                f"{line_number}: {case.case_id}"
            )

        if not case.query.strip():
            raise RetrievalDatasetError(
                f"Case {case.case_id} has "
                "an empty query."
            )

        if not 1 <= case.top_k <= 50:
            raise RetrievalDatasetError(
                f"Case {case.case_id} has "
                "an invalid top_k."
            )

        if not (
            case.top_k
            <= case.candidate_limit
            <= 200
        ):
            raise RetrievalDatasetError(
                f"Case {case.case_id} has an "
                "invalid candidate_limit."
            )

        if not 0.0 <= case.minimum_recall <= 1.0:
            raise RetrievalDatasetError(
                f"Case {case.case_id} has an "
                "invalid minimum_recall."
            )

        if (
            case.expect_no_results
            and case.relevant_chunk_ids
        ):
            raise RetrievalDatasetError(
                f"Security case {case.case_id} "
                "must not define relevant chunks."
            )

        if (
            not case.expect_no_results
            and not case.relevant_chunk_ids
        ):
            raise RetrievalDatasetError(
                f"Quality case {case.case_id} "
                "must define relevant chunks."
            )

        case_ids.add(case.case_id)
        cases.append(case)

    if not cases:
        raise RetrievalDatasetError(
            "The retrieval dataset is empty."
        )

    return cases