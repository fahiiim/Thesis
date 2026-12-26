# phase3: ISIC 2019 training matrix and leave-one-source-out

Generated 2026-12-26T15:47:37+06:00. GPU hours this phase: 7.85 (estimate 12.5).

## Gate: **FAIL**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 28/28 done |
| Every finished run has test metrics | PASS | ok |
| SCOPE non-inferior on validation: scope-swin-isic19-s1 vs bb-swin-isic19-s1 | FAIL | black-box minus SCOPE = +5.71 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-s2 vs bb-swin-isic19-s2 | FAIL | black-box minus SCOPE = +3.88 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-s3 vs bb-swin-isic19-s3 | FAIL | black-box minus SCOPE = +5.14 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-convnext-isic19-s1 vs bb-convnext-isic19-s1 | PASS | black-box minus SCOPE = +0.47 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-loso-ham vs bb-swin-isic19-loso-ham | FAIL | black-box minus SCOPE = +2.75 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-loso-bcn vs bb-swin-isic19-loso-bcn | FAIL | black-box minus SCOPE = +5.14 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-loso-msk vs bb-swin-isic19-loso-msk | FAIL | black-box minus SCOPE = +3.01 pts on val_bal_acc_bcts (margin 1.5) |
| SCOPE non-inferior on validation: scope-swin-isic19-s1-rerun vs bb-swin-isic19-s1-rerun | FAIL | black-box minus SCOPE = +5.02 pts on val_bal_acc_bcts (margin 1.5) |
| Cumulative GPU hours within budget | PASS | 24.82 / 60 h |

## Jobs

| Job | State |
|---|---|
| prepare-data-full | done |
| prior-masks-full | done |
| monet-pseudolabels-full | done |
| bb-swin-isic19-s1 | done |
| scope-swin-isic19-s1 | done |
| bb-swin-isic19-s2 | done |
| scope-swin-isic19-s2 | done |
| bb-swin-isic19-s3 | done |
| scope-swin-isic19-s3 | done |
| bb-convnext-isic19-s1 | done |
| scope-convnext-isic19-s1 | done |
| cbm-swin-isic19-s1 | done |
| bcos-vit-isic19-s1 | done |
| pipnet-convnext-isic19-s1 | done |
| bb-swin-isic19-loso-ham | done |
| scope-swin-isic19-loso-ham | done |
| bb-swin-isic19-loso-bcn | done |
| scope-swin-isic19-loso-bcn | done |
| bb-swin-isic19-loso-msk | done |
| scope-swin-isic19-loso-msk | done |
| posthoc-cbm-swin-isic19 | done |
| calibrate-runs | done |
| calibrate-runs-alt | done |
| bb-swin-isic19-s1-rerun | done |
| bb-swin-isic19-s2-rerun | done |
| scope-swin-isic19-s1-rerun | done |
| calibrate-runs-rerun | done |
| calibrate-runs-rerun-alt | done |

## Training runs

| job                        | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   val_bal_acc_bcts |   test_bal_acc_bcts |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:---------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|--------------------:|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| bb-swin-isic19-s1          | True   |           20 |        0.7007 |         0.6829 |             0.6958 |              0.6839 |             0.9357 |          0.6484 |        nan      |         nan      |             nan      |    273.5103 |     98.2017 |  0.3900 |
| scope-swin-isic19-s1       | True   |           20 |        0.6356 |         0.6154 |             0.6387 |              0.6131 |             0.9284 |          0.6780 |          0.8044 |           0.2024 |               0.3399 |    248.3753 |     98.1047 |  0.4141 |
| bb-swin-isic19-s2          | True   |           20 |        0.7134 |         0.6587 |             0.7025 |              0.6662 |             0.9410 |          0.6972 |        nan      |         nan      |             nan      |    273.4753 |     98.0510 |  0.3816 |
| scope-swin-isic19-s2       | True   |           20 |        0.6734 |         0.6453 |             0.6636 |              0.6416 |             0.9328 |          0.6824 |          0.8028 |           0.2063 |               0.2807 |    245.4328 |     97.8620 |  0.4288 |
| bb-swin-isic19-s3          | True   |           20 |        0.7153 |         0.6488 |             0.7078 |              0.6712 |             0.9381 |          0.6809 |        nan      |         nan      |             nan      |    270.7890 |     97.7956 |  0.3943 |
| scope-swin-isic19-s3       | True   |           20 |        0.6601 |         0.6383 |             0.6564 |              0.6316 |             0.9248 |          0.6854 |          0.7872 |           0.3707 |               0.2843 |    240.3447 |     97.8120 |  0.4303 |
| bb-convnext-isic19-s1      | True   |           20 |        0.7013 |         0.6683 |             0.6971 |              0.6631 |             0.9429 |          0.6632 |        nan      |         nan      |             nan      |    312.8837 |     97.3212 |  0.3271 |
| scope-convnext-isic19-s1   | True   |           20 |        0.6909 |         0.6738 |             0.6924 |              0.6725 |             0.9376 |          0.6898 |          0.8086 |           0.4431 |               0.1712 |    276.3743 |     96.8235 |  0.3904 |
| cbm-swin-isic19-s1         | True   |           20 |        0.6628 |         0.6508 |             0.6699 |              0.6546 |             0.9366 |          0.7016 |          0.7355 |         nan      |             nan      |    243.4332 |     97.5511 |  0.4377 |
| bcos-vit-isic19-s1         | True   |           20 |        0.5584 |         0.5605 |             0.6261 |              0.6034 |             0.9027 |          0.4151 |        nan      |         nan      |             nan      |    319.0141 |     98.0956 |  0.3371 |
| pipnet-convnext-isic19-s1  | True   |           29 |        0.6082 |         0.5815 |             0.6075 |              0.6049 |             0.9049 |          0.5037 |        nan      |         nan      |             nan      |    281.3520 |     98.8230 |  0.8496 |
| bb-swin-isic19-loso-ham    | True   |           20 |        0.6095 |         0.5809 |             0.6085 |              0.5832 |             0.8972 |          0.6176 |        nan      |         nan      |             nan      |    268.0298 |     96.0132 |  0.2523 |
| scope-swin-isic19-loso-ham | True   |           20 |        0.5856 |         0.5495 |             0.5810 |              0.5775 |             0.8887 |          0.6647 |          0.7895 |           0.1699 |               0.3171 |    240.2024 |     95.9294 |  0.2757 |
| bb-swin-isic19-loso-bcn    | True   |           20 |        0.7645 |         0.7491 |             0.7962 |              0.7585 |             0.9606 |          0.7216 |        nan      |         nan      |             nan      |    266.0017 |     95.3655 |  0.2159 |
| scope-swin-isic19-loso-bcn | True   |           20 |        0.7054 |         0.6809 |             0.7448 |              0.6807 |             0.9490 |          0.6824 |          0.8243 |           0.5148 |               0.2933 |    245.2304 |     95.4294 |  0.2362 |
| bb-swin-isic19-loso-msk    | True   |           20 |        0.6968 |         0.6506 |             0.6903 |              0.6458 |             0.9339 |          0.6607 |        nan      |         nan      |             nan      |    265.0070 |     95.6915 |  0.3848 |
| scope-swin-isic19-loso-msk | True   |           20 |        0.6585 |         0.6301 |             0.6601 |              0.6260 |             0.9274 |          0.6834 |          0.7687 |           0.1556 |               0.2331 |    240.4691 |     96.6361 |  0.4116 |
| bb-swin-isic19-s1-rerun    | True   |           20 |        0.6945 |         0.6699 |             0.6865 |              0.6710 |             0.9358 |          0.6869 |        nan      |         nan      |             nan      |    259.1725 |     97.9266 |  0.4051 |
| bb-swin-isic19-s2-rerun    | True   |           20 |        0.6908 |         0.6307 |             0.6865 |              0.6369 |             0.9324 |          0.7046 |        nan      |         nan      |             nan      |    260.7873 |     97.6890 |  0.4066 |
| scope-swin-isic19-s1-rerun | True   |           20 |        0.6336 |         0.6144 |             0.6363 |              0.6134 |             0.9276 |          0.6662 |          0.8113 |           0.2110 |               0.3519 |    240.4348 |     97.1494 |  0.4483 |

Review the logs under `runs/phase3/` before starting the next phase.
