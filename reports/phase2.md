# phase2: HAM10000 training matrix

Generated 2026-12-24T10:17:23+06:00. GPU hours this phase: 3.99 (estimate 6.5).

## Gate: **FAIL**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 22/22 done |
| Every finished run has test metrics | PASS | ok |
| SCOPE non-inferior on validation: scope-swin-ham-s1 vs bb-swin-ham-s1 | PASS | black-box minus SCOPE = -0.63 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-ham-s2 vs bb-swin-ham-s2 | PASS | black-box minus SCOPE = -2.73 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-ham-s3 vs bb-swin-ham-s3 | PASS | black-box minus SCOPE = -0.37 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-convnext-ham-s1 vs bb-convnext-ham-s1 | FAIL | black-box minus SCOPE = +9.64 pts on val_bal_acc_bcts (margin 1.5) |
| Cumulative GPU hours within budget | PASS | 13.89 / 60 h |

## Jobs

| Job | State |
|---|---|
| bb-swin-ham-s1 | done |
| scope-swin-ham-s1 | done |
| bb-swin-ham-s2 | done |
| scope-swin-ham-s2 | done |
| bb-swin-ham-s3 | done |
| scope-swin-ham-s3 | done |
| bb-convnext-ham-s1 | done |
| scope-convnext-ham-s1 | done |
| scope-swin-ham-nopen-s1 | done |
| cbm-swin-ham-s1 | done |
| cbm-swin-ham-s2 | done |
| cbm-swin-ham-s3 | done |
| bcos-vit-ham-s1 | done |
| pipnet-convnext-ham-s1 | done |
| pipnet-convnext-ham-s2 | done |
| pipnet-convnext-ham-s3 | done |
| posthoc-cbm-swin-ham | done |
| calibrate-runs | done |
| hpo-scope-convnext-lr0.0002 | done |
| hpo-scope-convnext-lr0.0002-hlr0.01 | done |
| hpo-scope-convnext-hlr0.01 | done |
| calibrate-runs-followup | done |

## Training runs

| job                                 | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   val_bal_acc_bcts |   test_bal_acc_bcts |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:------------------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|--------------------:|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| bb-swin-ham-s1                      | True   |           20 |        0.8159 |         0.7700 |             0.8223 |              0.7814 |             0.9671 |          0.7246 |             nan |         nan      |             nan      |    260.8576 |     95.1926 |  0.1573 |
| scope-swin-ham-s1                   | True   |           20 |        0.8216 |         0.7587 |             0.8287 |              0.7435 |             0.9473 |          0.6347 |             nan |           0.4934 |               0.2208 |    247.9168 |     94.9948 |  0.2129 |
| bb-swin-ham-s2                      | True   |           20 |        0.7860 |         0.7580 |             0.8073 |              0.7589 |             0.9644 |          0.7066 |             nan |         nan      |             nan      |    258.0243 |     94.0529 |  0.1629 |
| scope-swin-ham-s2                   | True   |           20 |        0.8017 |         0.7232 |             0.8346 |              0.7242 |             0.9581 |          0.6826 |             nan |           0.4379 |               0.3511 |    235.4078 |     95.4557 |  0.2134 |
| bb-swin-ham-s3                      | True   |           20 |        0.8355 |         0.7454 |             0.8244 |              0.7684 |             0.9478 |          0.6826 |             nan |         nan      |             nan      |    257.4901 |     94.8017 |  0.1654 |
| scope-swin-ham-s3                   | True   |           20 |        0.8262 |         0.7244 |             0.8282 |              0.7251 |             0.9516 |          0.7365 |             nan |           0.4607 |               0.2979 |    231.2478 |     94.7955 |  0.2229 |
| bb-convnext-ham-s1                  | True   |           20 |        0.8082 |         0.7804 |             0.8118 |              0.7917 |             0.9646 |          0.7365 |             nan |         nan      |             nan      |    328.5977 |     91.5522 |  0.1384 |
| scope-convnext-ham-s1               | True   |           20 |        0.6926 |         0.6576 |             0.7154 |              0.6688 |             0.9354 |          0.5269 |             nan |           0.5391 |               0.5296 |    293.0083 |     93.0030 |  0.1847 |
| scope-swin-ham-nopen-s1             | True   |           20 |        0.8017 |         0.7222 |             0.8094 |              0.7528 |             0.9682 |          0.6826 |             nan |           0.5178 |               0.6033 |    245.2687 |     95.3308 |  0.2202 |
| cbm-swin-ham-s1                     | True   |           20 |        0.8174 |         0.7735 |             0.8261 |              0.7826 |             0.9579 |          0.6407 |             nan |         nan      |             nan      |    262.8814 |     94.5744 |  0.1979 |
| cbm-swin-ham-s2                     | True   |           20 |        0.8235 |         0.7292 |             0.8262 |              0.7490 |             0.9617 |          0.6886 |             nan |         nan      |             nan      |    268.4396 |     94.1777 |  0.1970 |
| cbm-swin-ham-s3                     | True   |           20 |        0.7892 |         0.7579 |             0.7988 |              0.7788 |             0.9592 |          0.6407 |             nan |         nan      |             nan      |    257.5502 |     94.6431 |  0.2001 |
| bcos-vit-ham-s1                     | True   |           20 |        0.7329 |         0.7052 |             0.7578 |              0.7265 |             0.9385 |          0.4790 |             nan |         nan      |             nan      |    333.6537 |     92.3121 |  0.1353 |
| pipnet-convnext-ham-s1              | True   |           29 |        0.7549 |         0.6724 |             0.7693 |              0.6873 |             0.9316 |          0.6467 |             nan |         nan      |             nan      |    286.4959 |     96.7207 |  0.3393 |
| pipnet-convnext-ham-s2              | True   |           29 |        0.7633 |         0.6990 |             0.7385 |              0.7086 |             0.9411 |          0.5090 |             nan |         nan      |             nan      |    278.1207 |     97.7648 |  0.3473 |
| pipnet-convnext-ham-s3              | True   |           29 |        0.7488 |         0.7154 |             0.7569 |              0.7157 |             0.9378 |          0.5329 |             nan |         nan      |             nan      |    280.5291 |     97.8139 |  0.3448 |
| hpo-scope-convnext-lr0.0002         | True   |           20 |        0.7600 |         0.7260 |             0.7746 |              0.7366 |             0.9516 |          0.6168 |             nan |           0.5300 |               0.3966 |    287.3680 |     94.6765 |  0.1795 |
| hpo-scope-convnext-lr0.0002-hlr0.01 | True   |           20 |        0.8046 |         0.7371 |             0.8117 |              0.7448 |             0.9349 |          0.5689 |             nan |           0.4889 |               0.1850 |    291.2272 |     94.7032 |  0.1799 |
| hpo-scope-convnext-hlr0.01          | True   |           20 |        0.7354 |         0.7110 |             0.7477 |              0.7115 |             0.9537 |          0.6467 |             nan |           0.4698 |               0.2800 |    299.5212 |     94.1457 |  0.1794 |

Review the logs under `runs/phase2/` before starting the next phase.
