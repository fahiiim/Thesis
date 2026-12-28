Share of explanation maps that are constant over the image (no spatial evidence after rectification), per XAI set (seed 1).

| model                 | method               |   HAM10000 test |   PH2 |   Derm7pt |   MSK |   BCN20000 |   DDI |
|:----------------------|:---------------------|----------------:|------:|----------:|------:|-----------:|------:|
| B-cos ViT-B           | B-cos (intrinsic)    |           0     | 0     |     0     | 0     |       0    | 0     |
| B-cos ViT-B           | Integrated Gradients |           0     | 0     |     0     | 0     |       0    | 0     |
| Black box (Swin V2-B) | Grad-CAM             |           0     | 0     |     0     | 0     |       0    | 0     |
| Black box (Swin V2-B) | Integrated Gradients |           0     | 0     |     0     | 0     |       0    | 0     |
| PIP-Net (ConvNeXt-T)  | Integrated Gradients |           0     | 0     |     0     | 0     |       0    | 0     |
| PIP-Net (ConvNeXt-T)  | PIP-Net (intrinsic)  |           0     | 0     |     0     | 0     |       0    | 0     |
| SCOPE-v1 (Swin V2-B)  | Grad-CAM             |           0     | 0     |     0     | 0     |       0    | 0     |
| SCOPE-v1 (Swin V2-B)  | Integrated Gradients |           0     | 0     |     0     | 0     |       0    | 0     |
| SCOPE-v1 (Swin V2-B)  | SCOPE (intrinsic)    |           0.002 | 0.005 |     0.013 | 0.127 |       0.01 | 0.483 |
| SCOPE-v2 (Swin V2-B)  | Grad-CAM             |           0     | 0     |     0     | 0     |       0    | 0     |
| SCOPE-v2 (Swin V2-B)  | Integrated Gradients |           0     | 0     |     0     | 0     |       0    | 0     |
| SCOPE-v2 (Swin V2-B)  | SCOPE (intrinsic)    |           0     | 0.005 |     0.12  | 0.173 |       0.02 | 0.54  |
