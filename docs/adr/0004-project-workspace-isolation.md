# ADR 0004: Project workspace isolation

## Status

Accepted — 2026-09-08

## Context

RegIntel originally treated all documents and queries as one corpus. That is
unsafe for a platform assessing multiple manufacturer submissions because a
retrieval request could return evidence from an unrelated project. The global
document checksum constraint also prevented two projects from holding the same
reference file.

## Decision

Introduce `Project` as the aggregate root for a regulatory submission.
Documents and queries require a `project_id`; audit events may carry one for
project-level filtering. Both dense and sparse retrieval apply the project
predicate in their database queries. Explicit document filters are validated
against the requested project before retrieval starts.

Document checksum uniqueness is now `(project_id, checksum)`. A migration
creates a clearly labelled legacy workspace and moves existing documents and
queries into it before making their project foreign keys non-null.

The API requires project scope for document upload/list/read/reprocessing and
for query creation/readback. The web client stores only the selected project ID
and name locally; the database remains the source of truth.

## Consequences

- Project isolation is enforced in persistence and retrieval, not only in UI
  filtering.
- Existing records remain accessible in the legacy workspace after migration.
- Common regulatory knowledge must use a separate retrieval scope in the next
  architecture phase; it must not be represented as a fake manufacturer
  project.
- Authentication and project membership checks remain future hardening work.
