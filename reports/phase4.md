# phase4: Ablations, label-randomisation and planted shortcuts

Generated 2026-12-26T11:55:37+06:00. GPU hours this phase: 2.81 (estimate 4).

## Gate: **PASS**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 19/19 done |
| Every finished run has test metrics | PASS | ok |
| Shortcut learned (shortcut-ink-bb-swin-ham) | PASS | flip rate 1.0 |
| Shortcut learned (shortcut-ink-scope-swin-ham) | PASS | flip rate 1.0 |
| Shortcut learned (shortcut-ruler-bb-swin-ham) | PASS | flip rate 1.0 |
| Shortcut learned (shortcut-ruler-scope-swin-ham) | PASS | flip rate 1.0 |
| Cumulative GPU hours within budget | PASS | 23.56 / 60 h |

## Jobs

| Job | State |
|---|---|
| abl-scope-swin-ham-no-residual | done |
| abl-scope-swin-ham-no-align | done |
| abl-scope-swin-ham-no-artifact | done |
| abl-scope-swin-ham-no-pseudo | done |
| abl-scope-swin-ham-no-pixel | done |
| abl-scope-swin-ham-signed-head | done |
| abl-bb-swin-ham-artifact-aug | done |
| labelperm-bb-swin-ham | done |
| labelperm-scope-swin-ham | done |
| shortcut-ink-bb-swin-ham | done |
| shortcut-ink-scope-swin-ham | done |
| shortcut-ruler-bb-swin-ham | done |
| shortcut-ruler-scope-swin-ham | done |
| calibrate-runs | done |
| calibrate-runs-alt | done |
| xai-shortcut-ink-bb-swin-ham | done |
| xai-shortcut-ink-scope-swin-ham | done |
| xai-shortcut-ruler-bb-swin-ham | done |
| xai-shortcut-ruler-scope-swin-ham | done |

## Training runs

| job                            | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   val_bal_acc_bcts |   test_bal_acc_bcts |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:-------------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|--------------------:|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| abl-scope-swin-ham-no-residual | True   |           20 |        0.8017 |         0.7572 |             0.8062 |              0.7565 |             0.9394 |          0.5749 |             nan |           0.0000 |               0.0000 |    238.1608 |     96.1870 |  0.2184 |
| abl-scope-swin-ham-no-align    | True   |           20 |        0.8168 |         0.7332 |             0.8241 |              0.7498 |             0.9542 |          0.6946 |             nan |           0.0386 |               0.0726 |    238.5012 |     95.4948 |  0.2117 |
| abl-scope-swin-ham-no-artifact | True   |           20 |        0.8049 |         0.7372 |             0.8188 |              0.7211 |             0.9605 |          0.6826 |             nan |           0.4439 |               0.2852 |    259.6557 |     94.9042 |  0.2032 |
| abl-scope-swin-ham-no-pseudo   | True   |           20 |        0.7908 |         0.7426 |             0.7984 |              0.7331 |             0.9648 |          0.6886 |             nan |           0.1021 |               0.1483 |    233.2180 |     95.2525 |  0.2268 |
| abl-scope-swin-ham-no-pixel    | True   |           20 |        0.7952 |         0.7087 |             0.7965 |              0.7097 |             0.9563 |          0.6766 |             nan |           0.0674 |               0.1250 |    235.3420 |     94.6058 |  0.2285 |
| abl-scope-swin-ham-signed-head | True   |           20 |        0.7987 |         0.7279 |             0.8121 |              0.7516 |             0.9486 |          0.5689 |             nan |           0.0021 |               0.0101 |    250.1228 |     90.9855 |  0.2309 |
| abl-bb-swin-ham-artifact-aug   | True   |           20 |        0.8196 |         0.7879 |             0.8199 |              0.7939 |             0.9643 |          0.7186 |             nan |         nan      |             nan      |    242.9200 |     82.2625 |  0.2056 |
| labelperm-bb-swin-ham          | True   |           10 |        0.1532 |         0.1379 |             0.1633 |              0.2198 |             0.5384 |          0.0060 |             nan |         nan      |             nan      |    259.9231 |     72.8673 |  0.1133 |
| labelperm-scope-swin-ham       | True   |           10 |        0.1217 |         0.1192 |             0.2032 |              0.1483 |             0.5097 |          0.3832 |             nan |           0.1504 |               0.3741 |    245.8083 |     73.3875 |  0.1473 |
| shortcut-ink-bb-swin-ham       | True   |           20 |        0.7083 |         0.6343 |             0.7072 |              0.6222 |             0.9025 |          0.0000 |             nan |         nan      |             nan      |    249.3294 |     83.1029 |  0.2001 |
| shortcut-ink-scope-swin-ham    | True   |           20 |        0.7639 |         0.6759 |             0.7685 |              0.6868 |             0.8859 |          0.0000 |             nan |           0.4522 |               0.2971 |    235.5583 |     93.9349 |  0.2263 |
| shortcut-ruler-bb-swin-ham     | True   |           20 |        0.7235 |         0.6624 |             0.7386 |              0.6615 |             0.9188 |          0.0000 |             nan |         nan      |             nan      |    245.1830 |     94.2689 |  0.1799 |
| shortcut-ruler-scope-swin-ham  | True   |           20 |        0.7518 |         0.6744 |             0.7740 |              0.6709 |             0.9239 |          0.0000 |             nan |           0.2491 |               0.2885 |    246.3465 |     93.4376 |  0.2209 |

Review the logs under `runs/phase4/` before starting the next phase.
