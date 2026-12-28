Exploratory E1: intrinsic map minus the best non-perturbation post-hoc map (LIME, RISE and Score-CAM removed; they share the metrics' masking mechanism).

| model                | set           | metric            | versus                                   |   n |   scope |   posthoc |   difference | ci95               | superior   |   p_holm |
|:---------------------|:--------------|:------------------|:-----------------------------------------|----:|--------:|----------:|-------------:|:-------------------|:-----------|---------:|
| SCOPE-v1 (Swin V2-B) | HAM10000 test | SRG (blur, 16 px) | SmoothGrad (same SCOPE model)            | 600 |  2.3825 |    2.1689 |       0.2136 | [+0.1466, +0.2857] | yes        |    0.012 |
| SCOPE-v1 (Swin V2-B) | HAM10000 test | SRG (blur, 16 px) | EG-HAF (Swin-TCAM) (black-box twin)      | 600 |  2.3825 |    1.9114 |       0.4711 | [+0.3456, +0.5992] | yes        |    0.012 |
| SCOPE-v1 (Swin V2-B) | HAM10000 test | ROAD gap          | SmoothGrad (same SCOPE model)            | 600 |  0.4545 |    0.5405 |      -0.086  | [-0.1053, -0.0657] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | HAM10000 test | ROAD gap          | SmoothGrad (black-box twin)              | 600 |  0.4545 |    0.4449 |       0.0096 | [-0.0117, +0.0303] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | PH2           | SRG (blur, 16 px) | Grad-CAM (pre-LN) (same SCOPE model)     | 200 |  1.1818 |    1.3751 |      -0.1933 | [-0.3344, -0.0415] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | PH2           | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 200 |  1.1818 |    1.1244 |       0.0574 | [-0.1401, +0.2566] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | PH2           | ROAD gap          | SmoothGrad (same SCOPE model)            | 200 |  0.1995 |    0.4574 |      -0.2578 | [-0.2873, -0.2244] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | PH2           | ROAD gap          | SmoothGrad (black-box twin)              | 200 |  0.1995 |    0.313  |      -0.1135 | [-0.1457, -0.0791] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | Derm7pt       | SRG (blur, 16 px) | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  1.6814 |    1.7613 |      -0.0799 | [-0.2452, +0.0859] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | Derm7pt       | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 300 |  1.6814 |    1.5414 |       0.14   | [-0.0531, +0.3233] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | Derm7pt       | ROAD gap          | SmoothGrad (same SCOPE model)            | 300 |  0.2742 |    0.3274 |      -0.0533 | [-0.0796, -0.0250] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | Derm7pt       | ROAD gap          | AttnLRP (black-box twin)                 | 300 |  0.2742 |    0.3278 |      -0.0536 | [-0.0948, -0.0173] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | MSK           | SRG (blur, 16 px) | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  1.2894 |    1.6649 |      -0.3755 | [-0.4559, -0.2917] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | MSK           | SRG (blur, 16 px) | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  1.2894 |    1.7377 |      -0.4482 | [-0.6405, -0.2508] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | MSK           | ROAD gap          | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  0.2371 |    0.3141 |      -0.077  | [-0.0975, -0.0566] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | MSK           | ROAD gap          | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  0.2371 |    0.3945 |      -0.1575 | [-0.1908, -0.1259] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | BCN20000      | SRG (blur, 16 px) | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  2.4309 |    2.3746 |       0.0563 | [-0.1438, +0.2667] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | BCN20000      | SRG (blur, 16 px) | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  2.4309 |    2.313  |       0.1179 | [-0.1203, +0.3468] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | BCN20000      | ROAD gap          | SmoothGrad (same SCOPE model)            | 300 |  0.3343 |    0.374  |      -0.0397 | [-0.0773, -0.0022] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | BCN20000      | ROAD gap          | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  0.3343 |    0.4006 |      -0.0663 | [-0.0991, -0.0354] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | DDI           | SRG (blur, 16 px) | RA-EG-HAF (Swin-TCAM) (same SCOPE model) | 300 |  0.7434 |    1.1035 |      -0.3601 | [-0.4827, -0.2298] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | DDI           | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 300 |  0.7434 |    2.2393 |      -1.4959 | [-1.6967, -1.2904] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | DDI           | ROAD gap          | GradientSHAP (same SCOPE model)          | 300 |  0.0994 |    0.1848 |      -0.0854 | [-0.1089, -0.0608] | no         |    1     |
| SCOPE-v1 (Swin V2-B) | DDI           | ROAD gap          | RA-EG-HAF (Swin-TCAM) (black-box twin)   | 300 |  0.0994 |    0.3511 |      -0.2517 | [-0.2842, -0.2176] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | HAM10000 test | SRG (blur, 16 px) | SmoothGrad (same SCOPE model)            | 600 |  1.1875 |    1.4139 |      -0.2264 | [-0.3008, -0.1567] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | HAM10000 test | SRG (blur, 16 px) | EG-HAF (Swin-TCAM) (black-box twin)      | 600 |  1.1875 |    1.9114 |      -0.7239 | [-0.8458, -0.6072] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | HAM10000 test | ROAD gap          | Grad-CAM (pre-LN) (same SCOPE model)     | 600 |  0.4343 |    0.4953 |      -0.061  | [-0.0782, -0.0449] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | HAM10000 test | ROAD gap          | SmoothGrad (black-box twin)              | 600 |  0.4343 |    0.4449 |      -0.0107 | [-0.0350, +0.0128] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | PH2           | SRG (blur, 16 px) | Swin-TCAM (same SCOPE model)             | 200 |  0.3466 |    0.6231 |      -0.2766 | [-0.3385, -0.2185] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | PH2           | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 200 |  0.3466 |    1.1244 |      -0.7778 | [-0.9249, -0.6357] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | PH2           | ROAD gap          | Grad-CAM (pre-LN) (same SCOPE model)     | 200 |  0.2261 |    0.2365 |      -0.0104 | [-0.0226, +0.0029] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | PH2           | ROAD gap          | SmoothGrad (black-box twin)              | 200 |  0.2261 |    0.313  |      -0.0869 | [-0.1156, -0.0590] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | Derm7pt       | SRG (blur, 16 px) | Swin-TCAM (same SCOPE model)             | 300 |  0.6577 |    0.7883 |      -0.1306 | [-0.1922, -0.0820] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | Derm7pt       | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 300 |  0.6577 |    1.5414 |      -0.8837 | [-1.0675, -0.7073] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | Derm7pt       | ROAD gap          | EG-HAF v3 (Swin-TCAM) (same SCOPE model) | 300 |  0.208  |    0.2418 |      -0.0338 | [-0.0461, -0.0221] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | Derm7pt       | ROAD gap          | AttnLRP (black-box twin)                 | 300 |  0.208  |    0.3278 |      -0.1198 | [-0.1580, -0.0824] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | MSK           | SRG (blur, 16 px) | RA-EG-HAF (Swin-TCAM) (same SCOPE model) | 300 |  0.853  |    1.1884 |      -0.3354 | [-0.3998, -0.2748] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | MSK           | SRG (blur, 16 px) | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  0.853  |    1.7377 |      -0.8847 | [-1.0443, -0.7100] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | MSK           | ROAD gap          | EG-HAF (Swin-TCAM) (same SCOPE model)    | 300 |  0.2432 |    0.3109 |      -0.0677 | [-0.0864, -0.0496] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | MSK           | ROAD gap          | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  0.2432 |    0.3945 |      -0.1514 | [-0.1865, -0.1169] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | BCN20000      | SRG (blur, 16 px) | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  1.3767 |    1.4604 |      -0.0837 | [-0.1855, +0.0225] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | BCN20000      | SRG (blur, 16 px) | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  1.3767 |    2.313  |      -0.9363 | [-1.1138, -0.7661] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | BCN20000      | ROAD gap          | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  0.323  |    0.3051 |       0.0179 | [-0.0097, +0.0458] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | BCN20000      | ROAD gap          | EG-HAF v3 (Grad-CAM) (black-box twin)    | 300 |  0.323  |    0.4006 |      -0.0775 | [-0.1099, -0.0458] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | DDI           | SRG (blur, 16 px) | EG-HAF v3 (Swin-TCAM) (same SCOPE model) | 300 |  0.4386 |    0.6404 |      -0.2018 | [-0.2551, -0.1472] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | DDI           | SRG (blur, 16 px) | Swin-TCAM (black-box twin)               | 300 |  0.4386 |    2.2393 |      -1.8008 | [-1.9650, -1.6421] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | DDI           | ROAD gap          | Grad-CAM (pre-LN) (same SCOPE model)     | 300 |  0.1218 |    0.1761 |      -0.0543 | [-0.0716, -0.0383] | no         |    1     |
| SCOPE-v2 (Swin V2-B) | DDI           | ROAD gap          | RA-EG-HAF (Swin-TCAM) (black-box twin)   | 300 |  0.1218 |    0.3511 |      -0.2293 | [-0.2580, -0.2005] | no         |    1     |
