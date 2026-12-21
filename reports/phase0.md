# phase0: Setup and data: registry, cache, leakage audit, CSM-v2 priors (CPU only)

Generated 2026-12-20T12:11:36+06:00. GPU hours this phase: 0.00 (estimate 0).

## Gate: **PASS**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 2/2 done |
| Registry audit passes (counts, decode, one split per group, no cross-split ids) | PASS | see data/registry/audit.md |
| No oversized groups from near-duplicate merging | PASS | max group size 6 |
| Cumulative GPU hours within budget | PASS | 1.08 / 60 h |

## Jobs

| Job | State |
|---|---|
| prepare-data-ham | done |
| prior-masks-ham | done |

Review the logs under `runs/phase0/` before starting the next phase.
