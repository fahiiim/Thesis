# phase1: Tests, smoke runs, throughput, MONET pseudo-labels, HPO at full 20-epoch length

Generated 2026-12-23T12:57:41+06:00. GPU hours this phase: 8.76 (estimate 4).

## Gate: **PASS**

| Check | Result | Detail |
|---|---|---|
| All implemented jobs finished | PASS | 42/42 done |
| Unit tests pass | PASS | pytest -q tests |
| Throughput smoke-bb-swin | PASS | 160.84247119235908 img/s, mean util 45.60606060606061% |
| Throughput smoke-scope-swin | PASS | 161.5252705131457 img/s, mean util 61.94827586206897% |
| Throughput smoke-bb-convnext | PASS | 123.88441528591899 img/s, mean util 57.38297872340426% |
| Throughput smoke-scope-convnext | PASS | 137.30350509627536 img/s, mean util 60.107142857142854% |
| Throughput smoke-cbm-swin | PASS | 182.20250499171064 img/s, mean util 65.22222222222223% |
| Throughput smoke-bcos-vit | PASS | 80.66851636368764 img/s, mean util 48.891891891891895% |
| Throughput smoke-pipnet-convnext | PASS | 115.6871804731043 img/s, mean util 64.625% |
| MONET pseudo-labels calibrated on human labels | PASS | pigment_network: AUROC 0.74, negative_network: AUROC 0.54, streaks: AUROC 0.47, dots_globules: AUROC 0.63, milia_like_cysts: AUROC 0.50 |
| Preregistration frozen before Phase 2 | PASS | set the status line to 'Status: FROZEN (...)' |
| Cumulative GPU hours within budget | PASS | 9.91 / 60 h |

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
| hpo-bb-swin-lr0.0002 | done |
| hpo-bb-convnext-lr0.0002 | done |
| hpo-scope-swin-concept1.0-lr0.0002 | done |
| hpo-scope-swin-res0 | done |
| hpo-scope-swin-rlogit0.03 | done |
| hpo-scope-swin-rlogit0.1 | done |
| hpo-scope-swin-rlogit0.3 | done |
| hpo-scope-swin-hlr0.003 | done |
| hpo-scope-swin-hlr0.01 | done |
| hpo-scope-swin-hlr0.03 | done |
| hpo-scope-swin-hlr0.01-res0 | done |
| hpo-scope-swin-hlr0.01-rlogit0.1 | done |
| hpo-cbm-swin-hlr0.01 | done |
| hpo-scope-swin-cpath1.0 | done |
| hpo-scope-swin-cpath1.0-rlogit0.1 | done |
| hpo-scope-swin-cpath1.0-rlogit0.3 | done |

## Training runs

| job                                | done   |   epochs_run |   val_bal_acc |   test_bal_acc |   val_bal_acc_bcts |   test_bal_acc_bcts |   test_macro_auroc |   test_mel_sens |   concept_auroc |   residual_share |   decision_res_share |   img_per_s |   util_mean |   gpu_h |
|:-----------------------------------|:-------|-------------:|--------------:|---------------:|-------------------:|--------------------:|-------------------:|----------------:|----------------:|-----------------:|---------------------:|------------:|------------:|--------:|
| smoke-bb-swin                      | True   |            1 |        0.5135 |         0.4347 |             0.5098 |              0.4590 |             0.8730 |          0.5150 |             nan |         nan      |             nan      |    160.8425 |     45.6061 |  0.0189 |
| smoke-scope-swin                   | True   |            1 |        0.3026 |         0.2802 |             0.3630 |              0.2568 |             0.7965 |          0.0898 |             nan |           0.6062 |             nan      |    161.5253 |     61.9483 |  0.0161 |
| smoke-bb-convnext                  | True   |            1 |        0.3445 |         0.3186 |             0.4281 |              0.3424 |             0.8078 |          0.3293 |             nan |         nan      |             nan      |    123.8844 |     57.3830 |  0.0131 |
| smoke-scope-convnext               | True   |            1 |        0.2352 |         0.2639 |             0.2756 |              0.2547 |             0.7625 |          0.1677 |             nan |           0.3425 |             nan      |    137.3035 |     60.1071 |  0.0156 |
| smoke-cbm-swin                     | True   |            1 |        0.3254 |         0.3138 |             0.3448 |              0.3726 |             0.8009 |          0.3713 |             nan |         nan      |             nan      |    182.2025 |     65.2222 |  0.0150 |
| smoke-bcos-vit                     | True   |            1 |        0.4328 |         0.4506 |             0.5379 |              0.5556 |             0.8894 |          0.2455 |             nan |         nan      |             nan      |     80.6685 |     48.8919 |  0.0206 |
| smoke-pipnet-convnext              | True   |            4 |        0.2513 |         0.2619 |             0.3142 |              0.3435 |             0.7603 |          0.2455 |             nan |         nan      |             nan      |    115.6872 |     64.6250 |  0.0178 |
| hpo-bb-swin-lr2.5e-05              | True   |           20 |        0.7825 |         0.7574 |             0.7947 |              0.7747 |             0.9634 |          0.7964 |             nan |         nan      |             nan      |     89.2500 |     36.2975 |  0.4986 |
| hpo-bb-swin-lr5e-05                | True   |           20 |        0.8104 |         0.7817 |             0.8162 |              0.7885 |             0.9630 |          0.6766 |             nan |         nan      |             nan      |     86.7930 |     33.0352 |  0.5872 |
| hpo-bb-swin-lr0.0001               | True   |           20 |        0.8183 |         0.8047 |             0.8153 |              0.8132 |             0.9663 |          0.7305 |             nan |         nan      |             nan      |    256.7841 |     40.7086 |  0.2007 |
| hpo-scope-swin-default             | True   |           20 |        0.8039 |         0.7440 |             0.8268 |              0.7415 |             0.9637 |          0.5030 |             nan |           0.9341 |             nan      |    237.3926 |     96.2188 |  0.2157 |
| hpo-scope-swin-align0.2            | True   |           20 |        0.8080 |         0.7649 |             0.7981 |              0.7753 |             0.9647 |          0.5509 |             nan |           0.9302 |             nan      |    236.3331 |     95.9716 |  0.2156 |
| hpo-scope-swin-align0.05           | True   |           20 |        0.8143 |         0.7617 |             0.8252 |              0.7564 |             0.9662 |          0.6886 |             nan |           0.8465 |             nan      |    239.0085 |     96.3513 |  0.2113 |
| hpo-scope-swin-concept1.0          | True   |           20 |        0.8279 |         0.7612 |             0.8313 |              0.7655 |             0.9643 |          0.5808 |             nan |           0.9312 |             nan      |    239.7678 |     95.9038 |  0.2137 |
| hpo-scope-swin-res16               | True   |           20 |        0.8158 |         0.7731 |             0.8254 |              0.7842 |             0.9671 |          0.5030 |             nan |           0.9295 |             nan      |    247.0654 |     96.2487 |  0.2134 |
| hpo-scope-swin-lr5e-05             | True   |           20 |        0.8024 |         0.7350 |             0.8133 |              0.7442 |             0.9680 |          0.6287 |             nan |           0.9332 |             nan      |    236.6967 |     96.3406 |  0.2163 |
| hpo-bb-convnext-lr2.5e-05          | True   |           20 |        0.7635 |         0.7035 |             0.7817 |              0.7164 |             0.9629 |          0.5749 |             nan |         nan      |             nan      |    318.0956 |     45.0632 |  0.2740 |
| hpo-bb-convnext-lr5e-05            | True   |           20 |        0.7995 |         0.7357 |             0.8050 |              0.7186 |             0.9651 |          0.6527 |             nan |         nan      |             nan      |    333.7871 |     49.8610 |  0.2676 |
| hpo-bb-convnext-lr0.0001           | True   |           20 |        0.8065 |         0.7757 |             0.8121 |              0.7842 |             0.9674 |          0.5988 |             nan |         nan      |             nan      |    221.4399 |     73.9178 |  0.2747 |
| hpo-bcos-vit-lr5e-05               | True   |           20 |        0.7465 |         0.6764 |             0.7598 |              0.7240 |             0.9383 |          0.4431 |             nan |         nan      |             nan      |    330.2101 |     96.3103 |  0.1290 |
| hpo-bcos-vit-lr0.0001              | True   |           20 |        0.7567 |         0.7186 |             0.7553 |              0.7121 |             0.9409 |          0.5030 |             nan |         nan      |             nan      |    332.4328 |     96.7238 |  0.1298 |
| hpo-bcos-vit-lr0.0002              | True   |           20 |        0.7485 |         0.7029 |             0.7542 |              0.7108 |             0.9397 |          0.4970 |             nan |         nan      |             nan      |    318.1587 |     96.4871 |  0.1290 |
| hpo-pipnet-convnext-lr0.0001       | True   |           29 |        0.7759 |         0.7656 |             0.7865 |              0.7684 |             0.9535 |          0.6287 |             nan |         nan      |             nan      |    287.7823 |     97.5123 |  0.3397 |
| hpo-pipnet-convnext-lr0.0005       | True   |           29 |        0.8060 |         0.7374 |             0.8109 |              0.7291 |             0.9342 |          0.6826 |             nan |         nan      |             nan      |    289.8224 |     97.3484 |  0.3374 |
| hpo-bb-swin-lr0.0002               | True   |           20 |        0.8299 |         0.7807 |             0.8242 |              0.7892 |             0.9683 |          0.7784 |             nan |         nan      |             nan      |    268.5681 |     95.4417 |  0.1573 |
| hpo-bb-convnext-lr0.0002           | True   |           20 |        0.8302 |         0.7874 |             0.8390 |              0.7936 |             0.9656 |          0.6647 |             nan |         nan      |             nan      |    337.2637 |     92.1326 |  0.1321 |
| hpo-scope-swin-concept1.0-lr0.0002 | True   |           20 |        0.8230 |         0.7493 |             0.8155 |              0.7483 |             0.9689 |          0.7246 |             nan |           0.8659 |             nan      |    246.1212 |     95.8114 |  0.2092 |
| hpo-scope-swin-res0                | True   |           20 |        0.2892 |         0.2482 |             0.4685 |              0.4344 |             0.8672 |          0.6766 |             nan |           0.0000 |             nan      |    236.2095 |     95.3575 |  0.2145 |
| hpo-scope-swin-rlogit0.03          | True   |           20 |        0.8201 |         0.7360 |             0.8016 |              0.7266 |             0.9523 |          0.6647 |             nan |           0.8537 |             nan      |    243.9956 |     95.7130 |  0.2161 |
| hpo-scope-swin-rlogit0.1           | True   |           20 |        0.8205 |         0.7228 |             0.8183 |              0.7187 |             0.9052 |          0.5629 |             nan |           0.8483 |             nan      |    236.5948 |     96.0542 |  0.2155 |
| hpo-scope-swin-rlogit0.3           | True   |           20 |        0.8200 |         0.7205 |             0.8114 |              0.7046 |             0.9301 |          0.6647 |             nan |           0.7313 |               0.9719 |    237.3539 |     95.8484 |  0.2182 |
| hpo-scope-swin-hlr0.003            | True   |           20 |        0.8099 |         0.7624 |             0.8068 |              0.7928 |             0.9641 |          0.6826 |             nan |           0.8765 |               0.9935 |    238.6863 |     96.3709 |  0.2143 |
| hpo-scope-swin-hlr0.01             | True   |           20 |        0.8044 |         0.7218 |             0.7888 |              0.7268 |             0.9445 |          0.6946 |             nan |           0.8393 |               0.9818 |    244.0655 |     96.0855 |  0.2145 |
| hpo-scope-swin-hlr0.03             | True   |           20 |        0.8044 |         0.7470 |             0.8084 |              0.7447 |             0.9465 |          0.7246 |             nan |           0.8896 |               0.9790 |    234.7017 |     95.9369 |  0.2159 |
| hpo-scope-swin-hlr0.01-res0        | True   |           20 |        0.7911 |         0.6541 |             0.7841 |              0.6934 |             0.9403 |          0.6407 |             nan |           0.0000 |               0.0000 |    240.2544 |     95.2794 |  0.2148 |
| hpo-scope-swin-hlr0.01-rlogit0.1   | True   |           20 |        0.8059 |         0.7847 |             0.8145 |              0.7705 |             0.9396 |          0.6527 |             nan |           0.6336 |               0.6372 |    236.4597 |     95.4705 |  0.2167 |
| hpo-cbm-swin-hlr0.01               | True   |           20 |        0.8145 |         0.7517 |             0.8250 |              0.7609 |             0.9590 |          0.6647 |             nan |         nan      |             nan      |    254.5356 |     95.3245 |  0.1987 |
| hpo-scope-swin-cpath1.0            | True   |           20 |        0.8088 |         0.7590 |             0.8243 |              0.7783 |             0.9675 |          0.6347 |             nan |           0.5383 |               0.5939 |    239.2602 |     95.1961 |  0.2154 |
| hpo-scope-swin-cpath1.0-rlogit0.1  | True   |           20 |        0.7917 |         0.7430 |             0.8036 |              0.7446 |             0.9529 |          0.6228 |             nan |           0.5009 |               0.2193 |    242.8871 |     95.2608 |  0.2132 |
| hpo-scope-swin-cpath1.0-rlogit0.3  | True   |           20 |        0.8149 |         0.6802 |             0.8015 |              0.6849 |             0.9525 |          0.6766 |             nan |           0.2458 |               0.1097 |    229.4970 |     94.6278 |  0.2195 |

Review the logs under `runs/phase1/` before starting the next phase.
