# ADR 0002: Cross-encoder reranking

## Status

Rejected

## Context

RegIntel uses tenant-scoped hybrid retrieval combining semantic
and PostgreSQL full-text candidates through reciprocal rank fusion.

A local cross-encoder was evaluated as a second-stage reranker over
the top 20 hybrid candidates.

## Decision

Cross-encoder reranking will not be enabled by default. The evaluation
gate rejected it because the measured MRR improvement of 0.00 did not
meet the configured minimum improvement of 0.03.

This decision is provisional because the three quality cases in the
evaluation report still use `REPLACE_WITH_CHUNK_ID` instead of validated
relevant chunk identifiers. The ablation must be rerun with completed
ground-truth labels before reconsidering the default.

## Evidence

- Hybrid MRR: 0.00
- Reranked MRR: 0.00
- MRR delta: 0.00
- Hybrid Recall@5: 0.00
- Reranked Recall@5: 0.00
- Hybrid p95 latency: 31.07 ms
- Reranked p95 latency: 118.73 ms
- Reranker-only p95 latency: 90.75 ms
- End-to-end p95 latency increase: 87.66 ms
- Isolation pass rate: 100% for both strategies
- Evaluation cases: 5 total, comprising 3 quality cases and 2
  isolation cases
- Evaluation dataset version: not recorded in the report; source file
  was `evals/retrieval/golden.jsonl`
- Gate thresholds: minimum MRR gain 0.03 and maximum p95 latency
  increase 500 ms
- Gate result: rejected because the MRR improvement threshold was not
  met

## Consequences

The current report shows no measurable MRR or Recall@5 improvement.
All three quality queries were unchanged, while both tenant and project
isolation checks continued to pass.

Reranking increased end-to-end p95 latency by 87.66 ms, from 31.07 ms
to 118.73 ms. This increase is below the configured 500 ms limit, but
there is no measured quality gain to justify paying the latency cost.

Enabling the local cross-encoder would also require distributing and
loading a second model, allowing for model warm-up, and provisioning
additional memory and compute. The report measures reranker latency but
does not include resource-usage measurements.

Keeping reranking disabled preserves the simpler hybrid-retrieval path.
The cross-encoder implementation remains available for another ablation
after the evaluation labels are completed.

## Reconsideration criteria

Re-run the ablation when the embedding model, reranker, chunking
strategy, retrieval SQL or golden dataset changes.
