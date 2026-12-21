# Design: models, losses, baselines, EG-HAF v3, metrics

## Label spaces and concepts (`src/data/schema.py`)
- **Label spaces.**
  - HAM7 = akiec, bcc, bkl, df, mel, nv, vasc.
  - DX8 = HAM7 + scc, used for ISIC 2019.
- **20 concepts.**
  - Structures, indices 0–13:
    - pigment_network, atypical_pigment_network, negative_network;
    - streaks, irregular_streaks, dots_globules, irregular_dots_globules;
    - milia_like_cysts, blue_whitish_veil, regression_structures, irregular_pigmentation;
    - vascular_structures, atypical_vascular, arborizing_vessels.
  - Colours, indices 14–19: color_white, color_red, color_light_brown, color_dark_brown, color_blue_gray,
    color_black.
- **Concept label sources**, in priority order:
  1. Human labels `c_<concept>`: ISIC 2018 Task 2 attribute masks, Derm7pt, PH2.
  2. MONET pseudo-labels `p_<concept>`, weighted by `pw_<concept>`. MONET is a CLIP ViT-L/14
     dermatology model, calibrated on the human labels.

  `concept_targets(rows)` returns targets and weights, with weight 0 where a label is missing.
- **Mask bits in the cache.**
  - Bit 0: lesion ground truth.
  - Bits 1–5: ISIC 2018 attributes (network, negative network, streaks, milia, globules).
  - Bit 6: CSM-v2 prior lesion mask.
- **Input.** 224 px with ImageNet mean/std. Shades-of-Gray colour constancy (p = 6) is applied at train
  and eval time.

## SCOPE (`src/models/scope.py`)
The backbone grid z_p comes from Swin V2-B or ConvNeXt-B (torchvision, post-norm features). Definitions:
- a_k(p) = w_k·z_p + c_k, a 1×1 conv over K = 20 concepts. A_k = softplus(a_k).
- U_j = softplus(v_j·z_p + d_j), for J = 32 residual channels (HPO {16, 32}).
- logit_y = Σ_k W_yk mean_p A_k + Σ_j V_yj mean_p U_j + b_y.
- W = softplus(w_raw) ≥ 0, initialised at −2.

The explanation is E_y(p) = Σ_k W_yk A_k(p) + Σ_j V_yj U_j(p), which satisfies mean_p E_y + b_y = logit_y
exactly (Theorem 1). The head runs in fp32 with autocast off, so the identity holds to fp32 precision.

Other outputs:
- The image-level concept logit is the smooth max logsumexp(r·a)/r − log(n)/r, with r = 5.
- `residual_share` is the |contribution| fraction carried by U, and is reported per run.

**Losses** (`src/models/losses.py`, all sync-free and capture-safe):
- Class loss: balanced softmax, i.e. CE(logits + log_prior). Rows with y = −1 are concept-only and masked.
- `concept` (0.5, HPO {0.25, 0.5, 1}): weighted BCE on the image-level concept logits.
- `concept_pixel` (0.5): BCE of the concept maps against the max-pooled ISIC 2018 attribute masks
  (`has_attr` rows only).
- `align` (0.1, HPO {0.05, 0.1, 0.2}): positive explanation mass outside the lesion dilated by 16 px. The
  ground-truth mask is used where present, otherwise the prior.
- `artifact` (0.2): explanation mass on synthetic artifacts. Training inserts ruler, ink, vignette and hair
  artifacts with probability 0.3.
- `sparsity` 1e-4 (L1 on W) and `residual_l1` 1e-3 (L1 on V).

**Concept rows for the HAM protocol.** ISIC 2018 attribute images are borrowed from the ISIC 2019 train
split as `concept_train` rows with y = −1. Their groups are removed from every model's external sets.

## Other models
- **BlackBox**: backbone → mean pool → dropout 0.2 → linear.
- **JointCBM** (`cbm`): pooled features → 20 concept logits → sigmoid → linear.
- **B-cos ViT** (`src/models/bcos_vit.py`, `configs/models/bcos_vit.yaml`):
  - Official B-cos v2 `vitc_b_patch1_14` ImageNet weights (pip `bcos==0.1.3 --no-deps`, `einops`).
  - Input [x, 1−x] in [0, 1], built from the pipeline's normalised x.
  - A new BcosLinear head (same b and max_out) and logit bias log(1/(C−1)).
  - Loss `bcos_bce`: BCE with off-label targets 1/C, applied to logits + log_prior.
  - Weight decay 0. Learning-rate search over backbone {5e-5, 1e-4, 2e-4}, head 10×.
  - Explanation: the gradient×input contribution inside `explanation_mode`. It is not exactly complete,
    because the positional embedding is not attributed (gap about 5–10%).
  - No CAM methods (no torchvision feature taps).
- **PIP-Net** (`src/models/pipnet.py`, `scripts/train_pipnet.py`). Reproduces the official code at commit
  12c4da7:
  - **Model.**
    - ConvNeXt-Tiny with stride-2 convs that have more than 100 input channels set to stride 1, giving a
      26×26 grid.
    - The classifier is removed. A channel softmax gives 768 prototypes, followed by a max-pool and a
      NonNegLinear (no bias, init N(1, 0.1)).
    - Logits = log1p(out²). Inference zeroes presences below 0.1.
  - **Losses.** Alignment between two views, tanh, and NLL on logits + log_prior.
  - **Training stages** (scaled from the official 10 + 60 epochs):
    - Pretrain: 4 epochs, stages 6–7 only, alignment weight = epoch/P, tanh weight 5.
    - Train: 25 epochs with fresh optimizers.
      - The first 2 epochs train the classifier only.
      - The backbone is frozen up to epoch 5.
      - Weights: 5·align + 2·tanh + 2·class.
  - **Optimisation.**
    - AdamW with weight decay 0: classifier lr 0.05, net lr 5e-4 (search {1e-4, 5e-4}).
    - Net: cosine to lr/100.
    - Classifier: cosine warm restarts, T0 = 5, floor 1e-3.
    - After every classifier step: W ← clamp(W − 1e-3, 0).
  - Batch 32 pairs. One CUDA graph is captured per stage.
- **Post-hoc CBM** (`scripts/posthoc_cbm.py`, CPU apart from one embedding pass):
  - Black-box `best.pth` pooled features.
  - One LinearSVC CAV per concept, with C chosen on validation AUROC, or on a 20% held-out part of train
    when validation has no labels.
  - Concept scores = (f·v + b)/‖v‖.
  - Classifier: standardised scores → elastic-net logistic regression (l1_ratio 0.99, `alpha` grid; in
    scikit-learn 1.10 `alpha` replaces `C` and `penalty`), class_weight balanced, selected on validation.

## Shared training recipe (`configs/models/base.yaml`)
- **Schedule.** 20 epochs, batch 48, bf16 autocast. AdamW (fused, capturable).
- **Learning rates.**
  - Backbone: 1e-4 is the best tuned value for both Swin and ConvNeXt.
  - Head 3e-4. Weight decay 0.05. Warm-up 1 epoch, then cosine to 1%.
- **Regularisation.** Gradient clip 1.0. EMA 0.999, with warm-up min(d, (1+n)/(10+n)).
- **Selection.** The checkpoint with the highest validation balanced accuracy, raw or EMA.
- **Augmentation.** All on the GPU:
  - Crop scale 0.65–1 with log-aspect jitter ±0.2.
  - Full rotation and flip.
  - Brightness, contrast and saturation jitter 0.15; channel gain 0.05.

## EG-HAF v3 (`src/xai/egahf_v3.py`, `scripts/fit_gate.py`)
- **Gated map.** M = (N̂ + 0.01)·(1 − κ + κ·P), where N̂ is the neural map normalised to max 1 and P is the
  CSM-v2 prior. The neural map is Swin-TCAM or post-LayerNorm Grad-CAM.
- **Choice of κ.** κ is chosen per predicted class on validation only, with nested group-wise 5-fold CV over
  the grid 0–0.8. It maximises area-matched IoU subject to a blur-SRG drop of at most 0.02 vs κ = 0.
- **Nested rank anchoring.** Grids of 32, 16 and 8 px cells (7×7 ⊂ 14×14 ⊂ 28×28), protected fractions
  0.10, 0.25 and 0.50.
  - Dykstra projection onto the convex sets keeps the neural top-k and bottom sets on every grid, with
    exact single-set projections.
  - It returns the Euclidean-closest map (Proposition 3). Deletion and insertion inputs then equal the
    neural map's at the protected budgets.
- v2 is still available in `src/xai/gated_fusion.py`: `EvidenceGatedFusion` and `rank_anchored_fusion`.

## XAI suite (`scripts/run_xai_suite.py`, `src/xai/methods.py`)
- **Methods.**
  - CAM family: gradcam_post/pre, gradcampp, hirescam, layercam_stage3, swin_tcam, scorecam.
  - Gradient family: integrated_gradients, smoothgrad, gradient_shap.
  - Perturbation family: rise, lime_grid.
  - Intrinsic: scope, bcos, pipnet. `methods_for(model, requested)` adds a model's intrinsic method and
    drops CAM methods for B-cos and PIP-Net.
  - Control: center_gaussian.
- **Metrics.**
  - Faithfulness: deletion/insertion, SRG (blur and mean), ROAD.
  - Localisation: AM-IoU, saliency AUPRC, energy pointing game, always alongside the centre-Gaussian control
    and off-centre crops.
  - Concepts: concept AUROC, intervention gain.
  - Robustness: max-sensitivity.
  - Sanity: cascading randomisation, label permutation.
  - Shortcuts: planted ink and ruler artifacts; a shortcut counts as learned if at least 90% of predictions
    flip.
- **Modes.** main, sanity, robustness, shortcut.
- **Outputs.** Maps cached at 56×56 fp16. Results go to resumable parquet shards, and image ids already done
  are skipped.
- **Sample sizes.** About 600 images per set; 150–300 for the expensive methods.
