# phase1: Tests, smoke runs, throughput, MONET pseudo-labels, HPO at full 20-epoch length

Generated 2026-12-22T12:10:06+06:00. GPU hours this phase: 5.42 (estimate 4).

## Gate: **FAIL**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 26/26 done |
| Unit tests pass | PASS | pytest -q tests |
| Throughput smoke-bb-swin | FAIL | 5.56600529434758 img/s, mean util 10.59748427672956% |
| Throughput smoke-scope-swin | PASS | 161.5252705131457 img/s, mean util 61.94827586206897% |
| Throughput smoke-bb-convnext | PASS | 10.842555262152388 img/s, mean util 13.423076923076923% |
| Throughput smoke-scope-convnext | PASS | 137.30350509627536 img/s, mean util 60.107142857142854% |
| Throughput smoke-cbm-swin | PASS | 182.20250499171064 img/s, mean util 65.22222222222223% |
| Throughput smoke-bcos-vit | PASS | 80.66851636368764 img/s, mean util 48.891891891891895% |
| Throughput smoke-pipnet-convnext | PASS | 115.6871804731043 img/s, mean util 64.625% |
| MONET pseudo-labels calibrated on human labels | PASS | pigment_network: AUROC 0.74, negative_network: AUROC 0.54, streaks: AUROC 0.47, dots_globules: AUROC 0.63, milia_like_cysts: AUROC 0.50 |
| Preregistration frozen before Phase 2 | FAIL | set the status line to 'Status: FROZEN (...)' |
| Cumulative GPU hours within budget | PASS | 6.54 / 60 h |

## Jobs

| Job | State |
|---|---|
| unit-tests | done |
| monet-pseudolabels | done |
| smoke-bb-swin | done |
| smoke-scope-swin | done |
| smoke-bb-convnext | done |
| smoke-scope-convnext | done |
| smoke-cbm-swin | done |
| smoke-bcos-vit | done |
| smoke-pipnet-convnext | done |
| hpo-bb-swin-lr2.5e-05 | done |
| hpo-bb-swin-lr5e-05 | done |
| hpo-bb-swin-lr0.0001 | done |
| hpo-scope-swin-default | done |
| hpo-scope-swin-align0.2 | done |
| hpo-scope-swin-align0.05 | done |
| hpo-scope-swin-concept1.0 | done |
| hpo-scope-swin-res16 | done |
| hpo-scope-swin-lr5e-05 | done |
| hpo-bb-convnext-lr2.5e-05 | done |
| hpo-bb-convnext-lr5e-05 | done |
| hpo-bb-convnext-lr0.0001 | done |
| hpo-bcos-vit-lr5e-05 | done |
| hpo-bcos-vit-lr0.0001 | done |
| hpo-bcos-vit-lr0.0002 | done |
| hpo-pipnet-convnext-lr0.0001 | done |
| hpo-pipnet-convnext-lr0.0005 | done |

## Training runs

| job                          | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   img_per_s |   util_mean |   gpu_h |
|:-----------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|----------------:|----------------:|-----------------:|------------:|------------:|--------:|
| smoke-bb-swin                | True   |            1 |        0.4678 |         0.4269 |             0.8701 |          0.5569 |             nan |         nan      |      5.5660 |     10.5975 |  0.2664 |
| smoke-scope-swin             | True   |            1 |        0.3026 |         0.2802 |             0.7965 |          0.0898 |             nan |           0.6062 |    161.5253 |     61.9483 |  0.0161 |
| smoke-bb-convnext            | True   |            1 |        0.3445 |         0.3177 |             0.8079 |          0.3234 |             nan |         nan      |     10.8426 |     13.4231 |  0.1231 |
| smoke-scope-convnext         | True   |            1 |        0.2352 |         0.2639 |             0.7625 |          0.1677 |             nan |           0.3425 |    137.3035 |     60.1071 |  0.0156 |
| smoke-cbm-swin               | True   |            1 |        0.3254 |         0.3138 |             0.8009 |          0.3713 |             nan |         nan      |    182.2025 |     65.2222 |  0.0150 |
| smoke-bcos-vit               | True   |            1 |        0.4328 |         0.4506 |             0.8894 |          0.2455 |             nan |         nan      |     80.6685 |     48.8919 |  0.0206 |
| smoke-pipnet-convnext        | True   |            4 |        0.2513 |         0.2619 |             0.7603 |          0.2455 |             nan |         nan      |    115.6872 |     64.6250 |  0.0178 |
| hpo-bb-swin-lr2.5e-05        | True   |           20 |        0.7825 |         0.7574 |             0.9634 |          0.7964 |             nan |         nan      |     89.2500 |     36.2975 |  0.4986 |
| hpo-bb-swin-lr5e-05          | True   |           20 |        0.8104 |         0.7817 |             0.9630 |          0.6766 |             nan |         nan      |     86.7930 |     33.0352 |  0.5872 |
| hpo-bb-swin-lr0.0001         | True   |           20 |        0.8183 |         0.8047 |             0.9663 |          0.7305 |             nan |         nan      |    256.7841 |     40.7086 |  0.2007 |
| hpo-scope-swin-default       | True   |           20 |        0.8039 |         0.7440 |             0.9637 |          0.5030 |             nan |           0.9341 |    237.3926 |     96.2188 |  0.2157 |
| hpo-scope-swin-align0.2      | True   |           20 |        0.8080 |         0.7649 |             0.9647 |          0.5509 |             nan |           0.9302 |    236.3331 |     95.9716 |  0.2156 |
| hpo-scope-swin-align0.05     | True   |           20 |        0.8143 |         0.7617 |             0.9662 |          0.6886 |             nan |           0.8465 |    239.0085 |     96.3513 |  0.2113 |
| hpo-scope-swin-concept1.0    | True   |           20 |        0.8279 |         0.7612 |             0.9643 |          0.5808 |             nan |           0.9312 |    239.7678 |     95.9038 |  0.2137 |
| hpo-scope-swin-res16         | True   |           20 |        0.8158 |         0.7731 |             0.9671 |          0.5030 |             nan |           0.9295 |    247.0654 |     96.2487 |  0.2134 |
| hpo-scope-swin-lr5e-05       | True   |           20 |        0.8024 |         0.7350 |             0.9680 |          0.6287 |             nan |           0.9332 |    236.6967 |     96.3406 |  0.2163 |
| hpo-bb-convnext-lr2.5e-05    | True   |           20 |        0.7635 |         0.7035 |             0.9629 |          0.5749 |             nan |         nan      |    318.0956 |     45.0632 |  0.2740 |
| hpo-bb-convnext-lr5e-05      | True   |           20 |        0.7995 |         0.7357 |             0.9651 |          0.6527 |             nan |         nan      |    333.7871 |     49.8610 |  0.2676 |
| hpo-bb-convnext-lr0.0001     | True   |           20 |        0.8065 |         0.7757 |             0.9674 |          0.5988 |             nan |         nan      |    221.4399 |     73.9178 |  0.2747 |
| hpo-bcos-vit-lr5e-05         | True   |           20 |        0.7465 |         0.6764 |             0.9383 |          0.4431 |             nan |         nan      |    330.2101 |     96.3103 |  0.1290 |
| hpo-bcos-vit-lr0.0001        | True   |           20 |        0.7567 |         0.7186 |             0.9409 |          0.5030 |             nan |         nan      |    332.4328 |     96.7238 |  0.1298 |
| hpo-bcos-vit-lr0.0002        | True   |           20 |        0.7485 |         0.7029 |             0.9397 |          0.4970 |             nan |         nan      |    318.1587 |     96.4871 |  0.1290 |
| hpo-pipnet-convnext-lr0.0001 | True   |           29 |        0.7759 |         0.7656 |             0.9535 |          0.6287 |             nan |         nan      |    287.7823 |     97.5123 |  0.3397 |
| hpo-pipnet-convnext-lr0.0005 | True   |           29 |        0.8060 |         0.7374 |             0.9342 |          0.6826 |             nan |         nan      |    289.8224 |     97.3484 |  0.3374 |

Review the logs under `runs/phase1/` before starting the next phase.
