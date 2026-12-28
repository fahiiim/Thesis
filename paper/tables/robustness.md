Max-sensitivity (lower is more stable; HAM10000 test, seed 1).

| model                 | method               |   n |   max_sensitivity | ci95           |
|:----------------------|:---------------------|----:|------------------:|:---------------|
| Black box (Swin V2-B) | SmoothGrad           | 200 |             0.223 | [0.204, 0.244] |
| Black box (Swin V2-B) | Grad-CAM++           | 200 |             0.365 | [0.327, 0.404] |
| Black box (Swin V2-B) | Grad-CAM             | 200 |             0.381 | [0.342, 0.423] |
| Black box (Swin V2-B) | HiResCAM             | 200 |             0.381 | [0.342, 0.423] |
| Black box (Swin V2-B) | Swin-TCAM            | 200 |             0.397 | [0.365, 0.430] |
| Black box (Swin V2-B) | Grad-CAM (pre-LN)    | 200 |             0.568 | [0.528, 0.606] |
| Black box (Swin V2-B) | LayerCAM             | 200 |             0.909 | [0.867, 0.951] |
| Black box (Swin V2-B) | GradientSHAP         | 200 |             0.911 | [0.858, 0.967] |
| Black box (Swin V2-B) | Integrated Gradients | 200 |             0.98  | [0.934, 1.030] |
| Black box (Swin V2-B) | AttnLRP              | 200 |             1.148 | [1.095, 1.206] |
| SCOPE-v1 (Swin V2-B)  | SmoothGrad           | 200 |             0.13  | [0.123, 0.138] |
| SCOPE-v1 (Swin V2-B)  | SCOPE (intrinsic)    | 200 |             0.239 | [0.213, 0.266] |
| SCOPE-v1 (Swin V2-B)  | HiResCAM             | 200 |             0.39  | [0.349, 0.433] |
| SCOPE-v1 (Swin V2-B)  | Grad-CAM             | 200 |             0.407 | [0.366, 0.449] |
| SCOPE-v1 (Swin V2-B)  | Swin-TCAM            | 200 |             0.419 | [0.385, 0.454] |
| SCOPE-v1 (Swin V2-B)  | Grad-CAM++           | 200 |             0.431 | [0.394, 0.473] |
| SCOPE-v1 (Swin V2-B)  | Grad-CAM (pre-LN)    | 200 |             0.454 | [0.416, 0.493] |
| SCOPE-v1 (Swin V2-B)  | GradientSHAP         | 200 |             0.698 | [0.664, 0.734] |
| SCOPE-v1 (Swin V2-B)  | LayerCAM             | 200 |             0.871 | [0.819, 0.925] |
| SCOPE-v1 (Swin V2-B)  | Integrated Gradients | 200 |             0.971 | [0.937, 1.008] |
| SCOPE-v1 (Swin V2-B)  | AttnLRP              | 200 |             1.261 | [1.197, 1.334] |
