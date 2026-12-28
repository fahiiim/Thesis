SCOPE ablations, HAM10000 test (balanced-BCTS argmax, %): ablation minus its reference model (full SCOPE, or the black box for the artifact-augmentation row); 95% grouped paired bootstrap interval, seeds pooled within each draw. residual_share: mean share of the decision carried by the residual channel.

| version                        | ablation                          | bal_acc_reference   | bal_acc_ablation   |   difference | ci95           | macro_auroc   | mel_sens   | ece       | residual_share   |
|:-------------------------------|:----------------------------------|:--------------------|:-------------------|-------------:|:---------------|:--------------|:-----------|:----------|:-----------------|
| SCOPE-v2 (3 seeds)             | no residual channel               | 73.9 ± 0.6          | 71.2 ± 3.2         |        -2.71 | [-4.88, -0.42] | 0.955 ± 0.004 | 69.7 ± 4.8 | 2.6 ± 0.3 | 0.000 ± 0.000    |
| SCOPE-v2 (3 seeds)             | no pixel-level concept masks      | 73.9 ± 0.6          | 72.8 ± 3.1         |        -1.14 | [-3.47, +1.38] | 0.959 ± 0.002 | 67.1 ± 2.7 | 2.8 ± 0.5 | 0.208 ± 0.111    |
| SCOPE-v1 (seed 1, exploratory) | no prior alignment                | 74.4                | 75.0               |         0.63 | [-3.36, +3.74] | 0.954         | 69.5       | 3.8       | 0.073            |
| SCOPE-v1 (seed 1, exploratory) | no artifact counterfactuals       | 74.4                | 72.1               |        -2.24 | [-6.19, +0.95] | 0.960         | 69.5       | 2.9       | 0.285            |
| SCOPE-v1 (seed 1, exploratory) | no pixel-level concept masks      | 74.4                | 71.0               |        -3.38 | [-7.83, +0.51] | 0.956         | 68.9       | 3.3       | 0.125            |
| SCOPE-v1 (seed 1, exploratory) | no MONET pseudo-labels            | 74.4                | 73.3               |        -1.05 | [-6.19, +3.36] | 0.965         | 71.3       | 2.3       | 0.148            |
| SCOPE-v1 (seed 1, exploratory) | no residual channel               | 74.4                | 75.6               |         1.29 | [-3.90, +4.86] | 0.939         | 59.9       | 4.3       | 0.000            |
| SCOPE-v1 (seed 1, exploratory) | signed head (W unconstrained)     | 74.4                | 75.2               |         0.81 | [-2.82, +3.76] | 0.949         | 58.1       | 3.7       | 0.010            |
| SCOPE-v1 (seed 1, exploratory) | black box + artifact augmentation | 78.1                | 79.4               |         1.25 | [-2.33, +4.80] | 0.964         | 73.1       | 2.0       |                  |
