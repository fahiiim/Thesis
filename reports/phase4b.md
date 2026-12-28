# phase4b: E4 for SCOPE-v2: planted shortcuts (ink, ruler) on the v2 data

Generated 2026-12-28T15:40:42+06:00. GPU hours this phase: 0.48 (estimate 1).

## Gate: **PASS**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 4/4 done |
| Cumulative GPU hours within budget | PASS | 49.96 / 60 h |

## Jobs

| Job | State |
|---|---|
| shortcut-ink-scope-swin-ham-v2 | done |
| shortcut-ruler-scope-swin-ham-v2 | done |
| xai-shortcut-ink-scope-swin-ham-v2 | done |
| xai-shortcut-ruler-scope-swin-ham-v2 | done |

## Training runs

| job                              | done   |   epochs_run |   val_bal_acc |   test_bal_acc | val_bal_acc_bcts   | test_bal_acc_bcts   |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:---------------------------------|:-------|-------------:|--------------:|---------------:|:-------------------|:--------------------|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| shortcut-ink-scope-swin-ham-v2   | True   |           20 |        0.7097 |         0.6839 |                    |                     |             0.9262 |          0.0000 |             nan |           0.4569 |               0.3847 |    231.1248 |     96.1253 |  0.2418 |
| shortcut-ruler-scope-swin-ham-v2 | True   |           20 |        0.7284 |         0.6606 |                    |                     |             0.9068 |          0.0000 |             nan |           0.4535 |               0.3676 |    233.9406 |     95.2928 |  0.2421 |

Review the logs under `runs/phase4b/` before starting the next phase.
