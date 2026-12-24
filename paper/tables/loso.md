ISIC 2019 leave-one-source-out (Swin V2-B, seed 1): balanced accuracy (balanced-BCTS argmax, %) on the internal test split and on the source left out of training; 95% grouped paired bootstrap interval for SCOPE minus black box on the held-out source.

| source left out   | model     |   internal test |   on held-out source |   drop | SCOPE - black box (held-out)   |
|:------------------|:----------|----------------:|---------------------:|-------:|:-------------------------------|
| ham               | Black box |            58.3 |                 55.1 |   -3.2 |                                |
| ham               | SCOPE     |            57.8 |                 47.5 |  -10.3 | -7.62 [-9.93, -5.15]           |
| bcn               | Black box |            75.9 |                 46   |  -29.8 |                                |
| bcn               | SCOPE     |            68.1 |                 46.3 |  -21.8 | +0.26 [-2.27, +2.84]           |
| msk               | Black box |            64.6 |                 54.6 |  -10   |                                |
| msk               | SCOPE     |            62.6 |                 55.7 |   -6.9 | +1.17 [-0.84, +3.21]           |
