E2, concept AUROC: mean AUROC of concept logits against human concept labels (concepts with >= 5 positive and >= 5 negative images); SCOPE minus joint CBM, 95% grouped paired bootstrap interval (Swin V2-B, seeds pooled); Holm over cohorts and protocols.

| protocol   | cohort      |   concepts |   n_images | scope         | joint_cbm     |   difference | ci95               | superior   |   p_holm |
|:-----------|:------------|-----------:|-----------:|:--------------|:--------------|-------------:|:-------------------|:-----------|---------:|
| ham        | ext_derm7pt |         12 |        395 | 0.669 ± 0.006 | 0.637 ± 0.028 |       0.0319 | [+0.0167, +0.0465] | yes        |   0.003  |
| ham        | ext_ph2     |         12 |        200 | 0.653 ± 0.016 | 0.639 ± 0.012 |       0.0137 | [-0.0067, +0.0341] | no         |   0.2799 |
| ham        | ext_ddi     |          3 |        656 | 0.584 ± 0.007 | 0.580 ± 0.038 |       0.0044 | [-0.0278, +0.0383] | no         |   0.7926 |
| isic19     | ext_derm7pt |         12 |        395 | 0.665 ± 0.012 | 0.642         |       0.0113 | [-0.0030, +0.0270] | no         |   0.2799 |
| isic19     | ext_ph2     |         12 |        200 | 0.620 ± 0.014 | 0.635         |      -0.0181 | [-0.0433, +0.0062] | no         |   0.9255 |
| isic19     | ext_ddi     |          3 |        656 | 0.638 ± 0.004 | 0.551         |       0.0847 | [+0.0311, +0.1345] | yes        |   0.005  |
