E3 Secondary checkpoint rule (best validation balanced accuracy): sensitivity analysis only.: balanced accuracy, SCOPE minus black box (balanced-BCTS argmax, points; 95% grouped paired bootstrap interval; non-inferior if the lower bound > -1.5). Holm over the primary (pooled or single-seed) comparison of each protocol and backbone.

| protocol   | backbone   | comparison       |   difference | ci95           |   p_one_sided | noninferior   |   p_holm |
|:-----------|:-----------|:-----------------|-------------:|:---------------|--------------:|:--------------|---------:|
| isic19     | swin       | seed 1           |        -0.93 | [-3.91, +1.84] |        0.3573 | no            |          |
| isic19     | swin       | seed 2           |        -2.49 | [-5.67, +0.07] |        0.7651 | no            |          |
| isic19     | swin       | seed 3           |        -0.68 | [-3.77, +2.38] |        0.2959 | no            |          |
| isic19     | swin       | pooled (3 seeds) |        -1.36 | [-3.36, +0.61] |        0.4628 | no            |   0.4628 |
| isic19     | convnext   | seed 1           |         0.56 | [-3.33, +4.29] |        0.1664 | no            |   0.3328 |
