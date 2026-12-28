# phase2b: SCOPE-v2 and CBM-v2: human concept supervision (Derm7pt) + recalibrated MONET

Generated 2026-12-27T21:07:01+06:00. GPU hours this phase: 6.13 (estimate 6).

## Gate: **PASS**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 36/36 done |
| Cumulative GPU hours within budget | PASS | 32.34 / 60 h |

## Jobs

| Job | State |
|---|---|
| monet-recalibrate | done |
| scope-swin-ham-v2-s1 | done |
| cbm-swin-ham-v2-s1 | done |
| scope-swin-ham-v2-s2 | done |
| cbm-swin-ham-v2-s2 | done |
| scope-swin-ham-v2-s3 | done |
| cbm-swin-ham-v2-s3 | done |
| scope-swin-isic19-v2-s1 | done |
| cbm-swin-isic19-v2-s1 | done |
| scope-swin-isic19-v2-s2 | done |
| cbm-swin-isic19-v2-s2 | done |
| scope-swin-isic19-v2-s3 | done |
| cbm-swin-isic19-v2-s3 | done |
| abl-scope-swin-ham-v2-no-residual-s1 | done |
| abl-scope-swin-ham-v2-no-residual-s2 | done |
| abl-scope-swin-ham-v2-no-residual-s3 | done |
| abl-scope-swin-ham-v2-no-pixel-s1 | done |
| abl-scope-swin-ham-v2-no-pixel-s2 | done |
| abl-scope-swin-ham-v2-no-pixel-s3 | done |
| calibrate-runs | done |
| calibrate-runs-alt | done |
| infer-scope-swin-ham-v2-s1 | done |
| infer-cbm-swin-ham-v2-s1 | done |
| infer-scope-swin-ham-v2-s2 | done |
| infer-cbm-swin-ham-v2-s2 | done |
| infer-scope-swin-ham-v2-s3 | done |
| infer-cbm-swin-ham-v2-s3 | done |
| infer-scope-swin-isic19-v2-s1 | done |
| infer-cbm-swin-isic19-v2-s1 | done |
| infer-scope-swin-isic19-v2-s2 | done |
| infer-cbm-swin-isic19-v2-s2 | done |
| infer-scope-swin-isic19-v2-s3 | done |
| infer-cbm-swin-isic19-v2-s3 | done |
| calibrate-runs-external | done |
| infer-posthoc-cbm-swin-ham | done |
| infer-posthoc-cbm-swin-isic19 | done |

## Training runs

| job                                  | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   val_bal_acc_bcts |   test_bal_acc_bcts |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:-------------------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|--------------------:|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| scope-swin-ham-v2-s1                 | True   |           20 |        0.7961 |         0.7509 |             0.8008 |              0.7333 |             0.9424 |          0.7365 |        nan      |           0.4414 |               0.3648 |    245.8026 |     94.9634 |  0.2351 |
| cbm-swin-ham-v2-s1                   | True   |           20 |        0.7853 |         0.7439 |             0.8051 |              0.7406 |             0.9497 |          0.6108 |        nan      |         nan      |             nan      |    260.6928 |     94.8670 |  0.2132 |
| scope-swin-ham-v2-s2                 | True   |           20 |        0.7996 |         0.7639 |             0.8019 |              0.7391 |             0.9567 |          0.7186 |        nan      |           0.4570 |               0.3844 |    244.4602 |     95.0263 |  0.2324 |
| cbm-swin-ham-v2-s2                   | True   |           20 |        0.7992 |         0.7412 |             0.8058 |              0.7442 |             0.9626 |          0.6707 |        nan      |         nan      |             nan      |    268.5197 |     94.9495 |  0.2148 |
| scope-swin-ham-v2-s3                 | True   |           20 |        0.7819 |         0.7572 |             0.8221 |              0.7448 |             0.9571 |          0.6587 |        nan      |           0.4433 |               0.2898 |    232.7628 |     94.7804 |  0.2381 |
| cbm-swin-ham-v2-s3                   | True   |           20 |        0.8035 |         0.7623 |             0.8087 |              0.7574 |             0.9587 |          0.6647 |        nan      |         nan      |             nan      |    251.2400 |     94.5700 |  0.2264 |
| scope-swin-isic19-v2-s1              | True   |           20 |        0.6625 |         0.6435 |             0.6724 |              0.6396 |             0.9318 |          0.6928 |          0.7726 |           0.3764 |               0.3360 |    248.6443 |     89.4294 |  0.3021 |
| cbm-swin-isic19-v2-s1                | True   |           20 |        0.6779 |         0.6677 |             0.6670 |              0.6678 |             0.9349 |          0.6898 |          0.7031 |         nan      |             nan      |    271.1629 |     97.6123 |  0.4057 |
| scope-swin-isic19-v2-s2              | True   |           20 |        0.6680 |         0.6574 |             0.6645 |              0.6439 |             0.9384 |          0.6839 |          0.8015 |           0.3873 |               0.2932 |    248.5061 |     97.3973 |  0.4385 |
| cbm-swin-isic19-v2-s2                | True   |           20 |        0.7115 |         0.6332 |             0.6905 |              0.6379 |             0.9264 |          0.6470 |          0.7472 |         nan      |             nan      |    271.2619 |     97.9491 |  0.4040 |
| scope-swin-isic19-v2-s3              | True   |           20 |        0.6506 |         0.6497 |             0.6464 |              0.6383 |             0.9337 |          0.6765 |          0.7802 |           0.4035 |               0.2858 |    248.2116 |     97.6836 |  0.4382 |
| cbm-swin-isic19-v2-s3                | True   |           20 |        0.6753 |         0.6558 |             0.6842 |              0.6689 |             0.9354 |          0.6677 |          0.7467 |         nan      |             nan      |    271.1029 |     97.5549 |  0.4048 |
| abl-scope-swin-ham-v2-no-residual-s1 | True   |           20 |        0.7133 |         0.6730 |             0.7321 |              0.6783 |             0.9510 |          0.6707 |        nan      |           0.0000 |               0.0000 |    248.8306 |     95.6349 |  0.2246 |
| abl-scope-swin-ham-v2-no-residual-s2 | True   |           20 |        0.7712 |         0.7148 |             0.7826 |              0.7430 |             0.9579 |          0.6886 |        nan      |           0.0000 |               0.0000 |    249.1603 |     95.9579 |  0.2245 |
| abl-scope-swin-ham-v2-no-residual-s3 | True   |           20 |        0.7255 |         0.7079 |             0.7383 |              0.7145 |             0.9571 |          0.6287 |        nan      |           0.0000 |               0.0000 |    249.2600 |     96.0953 |  0.2245 |
| abl-scope-swin-ham-v2-no-pixel-s1    | True   |           20 |        0.7893 |         0.7105 |             0.8069 |              0.7224 |             0.9572 |          0.7186 |        nan      |           0.3887 |               0.3363 |    249.5864 |     95.9888 |  0.2231 |
| abl-scope-swin-ham-v2-no-pixel-s2    | True   |           20 |        0.8035 |         0.7504 |             0.8135 |              0.7613 |             0.9597 |          0.6407 |        nan      |           0.0929 |               0.1502 |    249.4868 |     96.1393 |  0.2234 |
| abl-scope-swin-ham-v2-no-pixel-s3    | True   |           20 |        0.7816 |         0.7162 |             0.7733 |              0.6992 |             0.9601 |          0.6946 |        nan      |           0.0812 |               0.1370 |    249.4139 |     96.3499 |  0.2232 |

Review the logs under `runs/phase2b/` before starting the next phase.
