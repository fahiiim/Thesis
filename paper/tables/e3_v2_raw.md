E3 for SCOPE-v2, raw argmax (secondary): balanced accuracy, SCOPE minus black box (raw argmax, points; 95% grouped paired bootstrap interval; non-inferior if the lower bound > -1.5). Holm over the primary (pooled or single-seed) comparison of each protocol and backbone.

| protocol   | backbone   | comparison       |   difference | ci95           |   p_one_sided | noninferior   |   p_holm |
|:-----------|:-----------|:-----------------|-------------:|:---------------|--------------:|:--------------|---------:|
| ham        | swin       | seed 1           |        -1.92 | [-7.24, +3.59] |        0.5512 | no            |          |
| ham        | swin       | seed 2           |         0.59 | [-5.57, +6.98] |        0.2534 | no            |          |
| ham        | swin       | seed 3           |         1.18 | [-4.76, +7.09] |        0.1794 | no            |          |
| ham        | swin       | pooled (3 seeds) |        -0.05 | [-4.60, +4.41] |        0.2554 | no            |   0.5107 |
| isic19     | swin       | seed 1           |        -3.94 | [-7.84, -0.32] |        0.8981 | no            |          |
| isic19     | swin       | seed 2           |        -0.13 | [-2.74, +2.14] |        0.1469 | no            |          |
| isic19     | swin       | seed 3           |         0.09 | [-3.22, +3.55] |        0.1844 | no            |          |
| isic19     | swin       | pooled (3 seeds) |        -1.33 | [-3.61, +0.77] |        0.4753 | no            |   0.5107 |
