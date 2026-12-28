E3, raw argmax (preregistered secondary): balanced accuracy, SCOPE minus black box (raw argmax, points; 95% grouped paired bootstrap interval; non-inferior if the lower bound > -1.5). Holm over the primary (pooled or single-seed) comparison of each protocol and backbone.

| protocol   | backbone   | comparison       |   difference | ci95            |   p_one_sided | noninferior   |   p_holm |
|:-----------|:-----------|:-----------------|-------------:|:----------------|--------------:|:--------------|---------:|
| ham        | swin       | seed 1           |        -1.13 | [-4.74, +2.57]  |        0.4328 | no            |          |
| ham        | swin       | seed 2           |        -3.48 | [-8.68, +1.77]  |        0.7661 | no            |          |
| ham        | swin       | seed 3           |        -2.1  | [-6.71, +3.09]  |        0.5602 | no            |          |
| ham        | swin       | pooled (3 seeds) |        -2.24 | [-4.91, +0.84]  |        0.6717 | no            |   1      |
| ham        | convnext   | seed 1           |       -12.28 | [-17.88, -6.44] |        0.9995 | no            |   1      |
| isic19     | swin       | seed 1           |        -6.75 | [-10.20, -3.39] |        0.9985 | no            |          |
| isic19     | swin       | seed 2           |        -1.34 | [-5.07, +1.95]  |        0.4838 | no            |          |
| isic19     | swin       | seed 3           |        -1.05 | [-4.42, +2.16]  |        0.3993 | no            |          |
| isic19     | swin       | pooled (3 seeds) |        -3.04 | [-5.58, -0.63]  |        0.9015 | no            |   1      |
| isic19     | convnext   | seed 1           |         0.55 | [-2.06, +3.21]  |        0.0645 | no            |   0.2579 |
