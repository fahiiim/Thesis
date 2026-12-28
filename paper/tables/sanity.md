Sanity checks (Adebayo et al.): mean Spearman correlation between the map of the trained model and the map after cascading parameter randomisation (head only, half of the backbone, all layers), and of a model retrained on permuted labels. Lower means the map depends on what the model learned.

| test                | model                 | method                |   head_only |    half |   all_layers |   n |
|:--------------------|:----------------------|:----------------------|------------:|--------:|-------------:|----:|
| cascading           | Black box (Swin V2-B) | AttnLRP               |      -0.215 |   0.001 |        0.001 | 200 |
| cascading           | Black box (Swin V2-B) | Grad-CAM              |      -0.01  |   0.041 |        0.123 | 200 |
| cascading           | Black box (Swin V2-B) | Grad-CAM (pre-LN)     |      -0.142 |   0.027 |       -0.058 | 200 |
| cascading           | Black box (Swin V2-B) | Grad-CAM++            |       0.604 |   0.048 |        0.253 | 200 |
| cascading           | Black box (Swin V2-B) | GradientSHAP          |       0.319 |   0.059 |        0.033 | 200 |
| cascading           | Black box (Swin V2-B) | HiResCAM              |      -0.01  |   0.041 |        0.123 | 200 |
| cascading           | Black box (Swin V2-B) | Integrated Gradients  |       0.404 |   0.136 |        0.061 | 200 |
| cascading           | Black box (Swin V2-B) | LayerCAM              |       0.343 |   0.054 |        0.004 | 200 |
| cascading           | Black box (Swin V2-B) | SmoothGrad            |       0.877 |   0.13  |        0.218 | 200 |
| cascading           | Black box (Swin V2-B) | Swin-TCAM             |       0.283 |   0.036 |        0.022 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | AttnLRP               |       0.382 |   0.008 |        0.001 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | Grad-CAM              |       0.092 |   0.018 |       -0.123 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | Grad-CAM (pre-LN)     |       0.075 |   0.041 |        0.044 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | Grad-CAM++            |       0.233 |   0.064 |        0.078 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | GradientSHAP          |       0.339 |   0.025 |        0.024 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | HiResCAM              |       0.119 |   0.006 |       -0.062 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | Integrated Gradients  |       0.394 |   0.119 |        0.059 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | LayerCAM              |       0.225 |   0.044 |        0.075 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | SCOPE (intrinsic)     |      -0.402 |   0.171 |        0.055 | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | SmoothGrad            |       0.902 |   0.197 |        0.25  | 200 |
| cascading           | SCOPE-v1 (Swin V2-B)  | Swin-TCAM             |       0.066 |   0.02  |       -0.019 | 200 |
| label randomisation | Black box (Swin V2-B) | AttnLRP               |     nan     | nan     |        0.128 | 184 |
| label randomisation | Black box (Swin V2-B) | EG-HAF (Grad-CAM)     |     nan     | nan     |        0.095 | 184 |
| label randomisation | Black box (Swin V2-B) | EG-HAF (Swin-TCAM)    |     nan     | nan     |        0.128 | 184 |
| label randomisation | Black box (Swin V2-B) | EG-HAF v3 (Grad-CAM)  |     nan     | nan     |        0.095 | 184 |
| label randomisation | Black box (Swin V2-B) | EG-HAF v3 (Swin-TCAM) |     nan     | nan     |        0.127 | 184 |
| label randomisation | Black box (Swin V2-B) | Grad-CAM              |     nan     | nan     |        0.087 | 184 |
| label randomisation | Black box (Swin V2-B) | Grad-CAM (pre-LN)     |     nan     | nan     |        0.034 | 184 |
| label randomisation | Black box (Swin V2-B) | Grad-CAM++            |     nan     | nan     |        0.133 | 181 |
| label randomisation | Black box (Swin V2-B) | GradientSHAP          |     nan     | nan     |        0.189 | 184 |
| label randomisation | Black box (Swin V2-B) | HiResCAM              |     nan     | nan     |        0.087 | 184 |
| label randomisation | Black box (Swin V2-B) | Integrated Gradients  |     nan     | nan     |        0.177 | 184 |
| label randomisation | Black box (Swin V2-B) | LayerCAM              |     nan     | nan     |        0.088 | 184 |
| label randomisation | Black box (Swin V2-B) | RA-EG-HAF (Grad-CAM)  |     nan     | nan     |        0.094 | 184 |
| label randomisation | Black box (Swin V2-B) | RA-EG-HAF (Swin-TCAM) |     nan     | nan     |        0.126 | 184 |
| label randomisation | Black box (Swin V2-B) | SmoothGrad            |     nan     | nan     |        0.379 | 184 |
| label randomisation | Black box (Swin V2-B) | Swin-TCAM             |     nan     | nan     |        0.118 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | AttnLRP               |     nan     | nan     |        0.532 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | EG-HAF (Grad-CAM)     |     nan     | nan     |        0.085 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | EG-HAF (Swin-TCAM)    |     nan     | nan     |        0.135 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | EG-HAF v3 (Grad-CAM)  |     nan     | nan     |        0.092 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | EG-HAF v3 (Swin-TCAM) |     nan     | nan     |        0.144 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | Grad-CAM              |     nan     | nan     |        0.038 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | Grad-CAM (pre-LN)     |     nan     | nan     |        0.213 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | Grad-CAM++            |     nan     | nan     |        0.167 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | GradientSHAP          |     nan     | nan     |        0.655 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | HiResCAM              |     nan     | nan     |       -0.02  | 181 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | Integrated Gradients  |     nan     | nan     |        0.622 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | LayerCAM              |     nan     | nan     |        0.166 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | RA-EG-HAF (Grad-CAM)  |     nan     | nan     |        0.063 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | RA-EG-HAF (Swin-TCAM) |     nan     | nan     |        0.121 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | SCOPE (intrinsic)     |     nan     | nan     |        0.82  | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | SmoothGrad            |     nan     | nan     |        0.834 | 184 |
| label randomisation | SCOPE-v1 (Swin V2-B)  | Swin-TCAM             |     nan     | nan     |        0.097 | 184 |
