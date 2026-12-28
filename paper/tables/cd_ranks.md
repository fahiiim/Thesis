Mean ranks across cohort x model blocks (Swin black box, SCOPE-v1, SCOPE-v2; expensive subset, so every method is scored on the same images). Friedman test and Nemenyi critical difference (alpha 0.05): methods whose mean ranks differ by less than CD are not distinguishable.

| metric            | method                    |   mean_rank |   k |   blocks |   friedman_p |   cd |
|:------------------|:--------------------------|------------:|----:|---------:|-------------:|-----:|
| SRG (blur, 16 px) | LIME                      |        1    |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | RISE                      |        2.17 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | EG-HAF (Swin-TCAM)        |        6.22 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | RA-EG-HAF (Swin-TCAM)     |        6.94 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | EG-HAF v3 (Swin-TCAM)     |        6.94 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Swin-TCAM                 |        7.94 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Grad-CAM (pre-LN)         |        9.11 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Grad-CAM++                |       10.33 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | EG-HAF (Grad-CAM)         |       10.39 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | EG-HAF v3 (Grad-CAM)      |       10.5  |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | RA-EG-HAF (Grad-CAM)      |       11    |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Grad-CAM                  |       11.69 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | HiResCAM                  |       12.08 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Centre Gaussian (control) |       12.67 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | GradientSHAP              |       13.17 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | SmoothGrad                |       13.28 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | AttnLRP                   |       13.39 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Integrated Gradients      |       16.17 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | LayerCAM                  |       16.83 |  20 |       18 |     9.25e-31 | 6.99 |
| SRG (blur, 16 px) | Score-CAM                 |       18.17 |  20 |       18 |     9.25e-31 | 6.99 |
| ROAD gap          | LIME                      |        1    |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | RISE                      |        3.61 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | EG-HAF (Swin-TCAM)        |        7.33 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | SmoothGrad                |        7.89 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | RA-EG-HAF (Swin-TCAM)     |        8.11 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | EG-HAF v3 (Swin-TCAM)     |        8.61 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Grad-CAM (pre-LN)         |        8.94 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | EG-HAF (Grad-CAM)         |        9.5  |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Grad-CAM++                |        9.89 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Swin-TCAM                 |        9.89 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | EG-HAF v3 (Grad-CAM)      |       10.78 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | RA-EG-HAF (Grad-CAM)      |       11    |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | AttnLRP                   |       11.39 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Centre Gaussian (control) |       12.56 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Grad-CAM                  |       12.67 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | GradientSHAP              |       13.28 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | HiResCAM                  |       13.94 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Integrated Gradients      |       15.17 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | LayerCAM                  |       16.06 |  20 |       18 |     1.85e-24 | 6.99 |
| ROAD gap          | Score-CAM                 |       18.39 |  20 |       18 |     1.85e-24 | 6.99 |
| AM-IoU            | Centre Gaussian (control) |        1.22 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | SmoothGrad                |        1.78 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | EG-HAF (Grad-CAM)         |        6.33 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | EG-HAF v3 (Swin-TCAM)     |        6.89 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | EG-HAF v3 (Grad-CAM)      |        7    |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | EG-HAF (Swin-TCAM)        |        7.22 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Grad-CAM (pre-LN)         |        8.67 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | RA-EG-HAF (Grad-CAM)      |        9.44 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Grad-CAM++                |        9.44 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | RA-EG-HAF (Swin-TCAM)     |       10.22 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | RISE                      |       11.78 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | LIME                      |       11.89 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | GradientSHAP              |       13.11 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Grad-CAM                  |       13.28 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Swin-TCAM                 |       13.56 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | HiResCAM                  |       13.83 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | LayerCAM                  |       14.56 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Integrated Gradients      |       15.56 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | Score-CAM                 |       16.11 |  20 |        9 |     4.15e-13 | 9.88 |
| AM-IoU            | AttnLRP                   |       18.11 |  20 |        9 |     4.15e-13 | 9.88 |
