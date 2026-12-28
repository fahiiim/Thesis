E2, concept AUROC: mean AUROC of concept logits against human concept labels (concepts with >= 5 positive and >= 5 negative images); SCOPE minus comparator, 95% grouped paired bootstrap interval (Swin V2-B, seeds pooled over the seeds both models have); Holm over the family.

| protocol   | cohort      | versus       |   concepts |   n_images | scope         | comparator    |   seeds_paired |   difference | ci95               | superior   |   p_holm |
|:-----------|:------------|:-------------|-----------:|-----------:|:--------------|:--------------|---------------:|-------------:|:-------------------|:-----------|---------:|
| ham        | ext_derm7pt | joint CBM    |         12 |        395 | 0.669 ± 0.006 | 0.637 ± 0.028 |              3 |       0.0319 | [+0.0167, +0.0465] | yes        |   0.006  |
| ham        | ext_derm7pt | post-hoc CBM |         12 |        395 | 0.669 ± 0.006 | 0.701         |              1 |      -0.0327 | [-0.0517, -0.0147] | no         |   1      |
| ham        | ext_ph2     | joint CBM    |         12 |        200 | 0.653 ± 0.016 | 0.639 ± 0.012 |              3 |       0.0137 | [-0.0067, +0.0341] | no         |   0.7356 |
| ham        | ext_ph2     | post-hoc CBM |         12 |        200 | 0.653 ± 0.016 | 0.633         |              1 |       0.0283 | [+0.0022, +0.0562] | yes        |   0.1899 |
| ham        | ext_ddi     | joint CBM    |          3 |        656 | 0.584 ± 0.007 | 0.580 ± 0.038 |              3 |       0.0044 | [-0.0278, +0.0383] | no         |   1      |
| ham        | ext_ddi     | post-hoc CBM |          3 |        656 | 0.584 ± 0.007 | 0.589         |              1 |      -0.0068 | [-0.0587, +0.0495] | no         |   1      |
| isic19     | ext_derm7pt | joint CBM    |         12 |        395 | 0.665 ± 0.012 | 0.642         |              1 |       0.0113 | [-0.0030, +0.0270] | no         |   0.6297 |
| isic19     | ext_derm7pt | post-hoc CBM |         12 |        395 | 0.665 ± 0.012 | 0.689         |              1 |      -0.0355 | [-0.0542, -0.0168] | no         |   1      |
| isic19     | ext_ph2     | joint CBM    |         12 |        200 | 0.620 ± 0.014 | 0.635         |              1 |      -0.0181 | [-0.0433, +0.0062] | no         |   1      |
| isic19     | ext_ph2     | post-hoc CBM |         12 |        200 | 0.620 ± 0.014 | 0.659         |              1 |      -0.0418 | [-0.0651, -0.0190] | no         |   1      |
| isic19     | ext_ddi     | joint CBM    |          3 |        656 | 0.638 ± 0.004 | 0.551         |              1 |       0.0847 | [+0.0311, +0.1345] | yes        |   0.011  |
| isic19     | ext_ddi     | post-hoc CBM |          3 |        656 | 0.638 ± 0.004 | 0.645         |              1 |      -0.0093 | [-0.0600, +0.0429] | no         |   1      |
