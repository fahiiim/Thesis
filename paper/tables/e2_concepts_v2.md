E2 for SCOPE-v2 (secondary, declared 2026-12-27): mean AUROC of concept logits against human concept labels (concepts with >= 5 positive and >= 5 negative images); SCOPE minus comparator, 95% grouped paired bootstrap interval (Swin V2-B, seeds pooled over the seeds both models have); Holm over the family.

| protocol   | cohort      | versus       |   concepts |   n_images | scope         | comparator    |   seeds_paired |   difference | ci95               | superior   |   p_holm |
|:-----------|:------------|:-------------|-----------:|-----------:|:--------------|:--------------|---------------:|-------------:|:-------------------|:-----------|---------:|
| ham        | ext_derm7pt | joint CBM-v2 |         12 |        395 | 0.851 ± 0.006 | 0.809 ± 0.019 |              3 |       0.0423 | [+0.0329, +0.0533] | yes        |   0.006  |
| ham        | ext_derm7pt | SCOPE-v1     |         12 |        395 | 0.851 ± 0.006 | 0.669 ± 0.006 |              3 |       0.182  | [+0.1590, +0.2046] | yes        |   0.006  |
| ham        | ext_ph2     | joint CBM-v2 |         12 |        200 | 0.738 ± 0.023 | 0.649 ± 0.056 |              3 |       0.0896 | [+0.0630, +0.1142] | yes        |   0.006  |
| ham        | ext_ph2     | SCOPE-v1     |         12 |        200 | 0.738 ± 0.023 | 0.653 ± 0.016 |              3 |       0.0852 | [+0.0623, +0.1082] | yes        |   0.006  |
| ham        | ext_ddi     | joint CBM-v2 |          3 |        656 | 0.542 ± 0.011 | 0.567 ± 0.076 |              3 |      -0.0257 | [-0.0667, +0.0138] | no         |   1      |
| ham        | ext_ddi     | SCOPE-v1     |          3 |        656 | 0.542 ± 0.011 | 0.584 ± 0.007 |              3 |      -0.0428 | [-0.0739, -0.0102] | no         |   1      |
| isic19     | ext_derm7pt | joint CBM-v2 |         12 |        395 | 0.824 ± 0.008 | 0.776 ± 0.029 |              3 |       0.0485 | [+0.0373, +0.0600] | yes        |   0.006  |
| isic19     | ext_derm7pt | SCOPE-v1     |         12 |        395 | 0.824 ± 0.008 | 0.665 ± 0.012 |              3 |       0.1589 | [+0.1351, +0.1817] | yes        |   0.006  |
| isic19     | ext_ph2     | joint CBM-v2 |         12 |        200 | 0.705 ± 0.004 | 0.637 ± 0.053 |              3 |       0.0674 | [+0.0447, +0.0902] | yes        |   0.006  |
| isic19     | ext_ph2     | SCOPE-v1     |         12 |        200 | 0.705 ± 0.004 | 0.620 ± 0.014 |              3 |       0.0847 | [+0.0577, +0.1114] | yes        |   0.006  |
| isic19     | ext_ddi     | joint CBM-v2 |          3 |        656 | 0.598 ± 0.024 | 0.574 ± 0.054 |              3 |       0.0239 | [-0.0180, +0.0642] | no         |   0.5257 |
| isic19     | ext_ddi     | SCOPE-v1     |          3 |        656 | 0.598 ± 0.024 | 0.638 ± 0.004 |              3 |      -0.0405 | [-0.0591, -0.0220] | no         |   1      |
