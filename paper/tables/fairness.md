DDI malignancy AUROC (sum of malignant-class probabilities) overall and by Fitzpatrick group (fst12 = I–II, fst34 = III–IV, fst56 = V–VI); mean ± SD over seeds.

| protocol   | model                                  |   seeds | auroc         | auroc_fst12   | auroc_fst34   | auroc_fst56   |
|:-----------|:---------------------------------------|--------:|:--------------|:--------------|:--------------|:--------------|
| ham        | Black box (Swin V2-B)                  |       3 | 0.624 ± 0.012 | 0.560 ± 0.019 | 0.711 ± 0.011 | 0.570 ± 0.024 |
| ham        | SCOPE (Swin V2-B)                      |       3 | 0.621 ± 0.010 | 0.543 ± 0.050 | 0.730 ± 0.016 | 0.561 ± 0.031 |
| ham        | SCOPE, no residual penalty (Swin V2-B) |       1 | 0.614         | 0.548         | 0.710         | 0.552         |
| ham        | Joint CBM (Swin V2-B)                  |       3 | 0.613 ± 0.009 | 0.517 ± 0.009 | 0.689 ± 0.026 | 0.618 ± 0.017 |
| ham        | Post-hoc CBM (Swin V2-B)               |       1 | 0.539         | 0.447         | 0.576         | 0.585         |
| ham        | Black box (ConvNeXt-B)                 |       1 | 0.637         | 0.593         | 0.717         | 0.583         |
| ham        | SCOPE (ConvNeXt-B)                     |       1 | 0.609         | 0.606         | 0.685         | 0.525         |
| ham        | B-cos ViT-B                            |       1 | 0.615         | 0.612         | 0.693         | 0.495         |
| ham        | PIP-Net (ConvNeXt-T)                   |       3 | 0.555 ± 0.030 | 0.522 ± 0.038 | 0.621 ± 0.051 | 0.500 ± 0.035 |
| ham        | SCOPE-v2 (Swin V2-B)                   |       3 | 0.625 ± 0.034 | 0.554 ± 0.032 | 0.718 ± 0.040 | 0.565 ± 0.040 |
| ham        | Joint CBM-v2 (Swin V2-B)               |       3 | 0.636 ± 0.045 | 0.579 ± 0.045 | 0.720 ± 0.040 | 0.582 ± 0.061 |
| isic19     | Black box (Swin V2-B)                  |       3 | 0.625 ± 0.041 | 0.563 ± 0.053 | 0.726 ± 0.023 | 0.564 ± 0.063 |
| isic19     | SCOPE (Swin V2-B)                      |       3 | 0.616 ± 0.030 | 0.505 ± 0.061 | 0.726 ± 0.050 | 0.588 ± 0.025 |
| isic19     | Joint CBM (Swin V2-B)                  |       1 | 0.629         | 0.523         | 0.704         | 0.637         |
| isic19     | Post-hoc CBM (Swin V2-B)               |       1 | 0.558         | 0.499         | 0.563         | 0.609         |
| isic19     | Black box (ConvNeXt-B)                 |       1 | 0.622         | 0.551         | 0.719         | 0.582         |
| isic19     | SCOPE (ConvNeXt-B)                     |       1 | 0.639         | 0.537         | 0.743         | 0.606         |
| isic19     | B-cos ViT-B                            |       1 | 0.589         | 0.531         | 0.636         | 0.579         |
| isic19     | PIP-Net (ConvNeXt-T)                   |       1 | 0.607         | 0.615         | 0.651         | 0.549         |
| isic19     | SCOPE-v2 (Swin V2-B)                   |       3 | 0.617 ± 0.020 | 0.509 ± 0.015 | 0.734 ± 0.036 | 0.583 ± 0.015 |
| isic19     | Joint CBM-v2 (Swin V2-B)               |       3 | 0.636 ± 0.052 | 0.564 ± 0.075 | 0.713 ± 0.058 | 0.614 ± 0.041 |
