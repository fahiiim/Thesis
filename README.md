# Thesis pipeline (December 2026 revision)

**New work starts in [START_HERE.md](START_HERE.md).** The thesis now develops SCOPE, an interpretable-by-design
dermoscopy classifier whose explanation maps sum exactly to the logit, and EG-HAF v3, a model-agnostic
post-hoc fusion with nested-grid rank anchoring. Experiments run phase by phase within a 60 GPU-hour budget
(`python -m scripts.phase status`). The hypotheses and endpoints are in [PREREGISTRATION.md](PREREGISTRATION.md).
The original CG-HAF material below and the runners in `legacy/` are kept for provenance.

---

# CG-HAF: Clinically-Guided Hybrid Attention Fusion Swin Transformer for Dermatoscopic Diagnosis

**Revision status.** The [updated manuscript PDF](paper/main.pdf) and [LaTeX source](paper/main.tex) report the 22-epoch lesion-grouped classifier and the rank-anchored XAI experiments. The [senior review](SENIOR_REVIEW.md) documents the test metrics, remaining cohort limitations, and publication requirements. The original CG-HAF experiments are described below.

For new RTX 5070 training, run the following command with the complete lesion metadata. It saves the split, selected checkpoint, training history and per-image test logits in the run directory.

```powershell
python -m scripts.train_rtx5070 --metadata data/ham10000/HAM10000_metadata.csv --images data/external_isic2019/extracted/train-image/image --run-dir runs/ham10000-full-seed42
```

The default batch sweep selects a size based on throughput and memory. To use CUDA Graph replay, pass `--cuda-graph` with a measured `--batch-size`. For a local training run, `python -m scripts.run_xai_benchmark_v2 --run-dir runs/<run>` evaluates the frozen test partition and saves per-image metrics.

Use `--objective balanced-softmax` for the class-balanced training recipe. Run `python -m scripts.run_rank_anchored_xai --run-dir runs/<run> --per-class 12` to generate paired attribution metrics, exact patch-set checks and figures for a selected checkpoint.

Official PyTorch implementation of **CG-HAF (Clinically-Guided Hybrid Attention Fusion)**, a medical explainable AI (XAI) framework that bridges the gap between deep hierarchical vision transformer representations and established dermatological semiology (ABCD criteria).

---

## Architectural Overview

Standard post-hoc attribution methods (e.g., Grad-CAM, Integrated Gradients) when applied to Vision Transformers often produce noisy, diffuse, or anatomically ungrounded saliency maps. CG-HAF solves this by coupling a dual-stream attribution pipeline:

1. **Clinical Saliency Mask ($\mathcal{M}_{\text{CSM}}$)**: Computes deterministic clinical feature descriptors based on the dermatological ABCD criteria (Asymmetry, Border irregularity, Color variegation, and Diameter) through vectorized morphological and color-space decomposition.
2. **Gradient Coherence Weighting ($\mathcal{M}_{\text{GCW}}$)**: Extracts channel-wise gradients backpropagated through Swin Transformer V2 hierarchical shifted-window self-attention blocks (Stages 3 and 4).
3. **Convex Hybrid Fusion ($\mathcal{M}_{\text{CG-HAF}}$)**:
   $$\mathcal{M}_{\text{CG-HAF}} = (1 - \lambda) \cdot \mathcal{M}_{\text{GCW}} + \lambda \cdot \mathcal{M}_{\text{CSM}}, \quad \lambda \in [0, 1]$$

```text
Input Dermoscopy (224x224x3, Unsegmented)
       │
       ├─────────────────────────────────────────┐
       ▼                                         ▼
[Clinical Stream: ABCD Rule]            [Neural Stream: Swin V2-B]
  • Morphological Asymmetry (A)           • Patch Partition & Linear Embedding
  • Margin Morphological Band (B)         • Hierarchical Shifted-Window Attention (Stages 1-4)
  • Multichannel Color Variance (C)       • Classification Head (BatchNorm1d)
  • Mass Diameter Projection (D)          • Multi-Scale Gradient Coherence Weighting (GCW)
       │                                         │
       ▼                                         ▼
Clinical Saliency Mask (CSM)           Gradient Coherence Weighting (GCW)
       │                                         │
       └────────────────────┬────────────────────┘
                            ▼
               Convex Attention Fusion (λ = 0.5)
                            ▼
                Final CG-HAF Saliency Map
```

---

## Repository Structure

```text
├── configs/
│   └── config.yaml                     # Centralized hyperparameters & GPU runtime specs
├── data/                               # Local datasets (HAM10000, Tschandl GT masks, ISIC 2019)
├── weights/                            # Model checkpoints
│   └── swin_vit_xai_model.pth          # Fine-tuned Swin Transformer V2-B (87.2M params)
├── paper/                              # Publication-grade research paper
│   ├── main.tex                        # Master single-column LaTeX manuscript source
│   ├── main.pdf                        # Fully compiled 19-page research paper
│   ├── references.bib                  # Curated BibTeX bibliography
│   └── figures/                        # High-resolution 300 DPI figures and TikZ schematics
├── src/
│   ├── models/
│   │   └── swin_classifier.py          # Swin-V2-B backbone + custom BatchNorm head
│   ├── xai/
│   │   ├── csm.py                      # Vectorized clinical ABCD mask generator
│   │   ├── gcw.py                      # Hierarchical Gradient Coherence Weighting (Stages 3 & 4)
│   │   └── fusion.py                   # Convex combination & dynamic range normalization
│   ├── evaluation/
│   │   ├── metrics.py                  # Pointing Game Hit Rate, Energy Inside Mask
│   │   ├── faithfulness.py             # Deletion / Insertion AUC pixel perturbation
│   │   ├── sanity_checks.py            # Adebayo cascading parameter randomization
│   │   └── xai_benchmarks.py           # Grad-CAM, Integrated Gradients, SmoothGrad baselines
│   └── utils/
│       └── visualizer.py               # 300+ DPI multi-panel journal visualization engine
├── run_eval_pipeline.py                # Class-stratified evaluation on unsegmented lesions
├── run_journal_benchmarks.py           # Multi-method benchmark (CG-HAF vs. 5 Baselines)
├── run_adebayo_check.py                # Parameter randomization sanity check
├── run_ablation_lambda.py              # Sensitivity ablation over fusion parameter λ
├── run_external_validation.py          # Multi-center external cohort validation (MSKCC & BCN_20000)
└── outputs/
    ├── figures/                        # High-resolution 300 DPI publication plots
    └── tables/                         # CSV and LaTeX formatted tables for manuscript
```

---

## Hardware Acceleration & Environment

This repository is optimized for high-throughput inference on NVIDIA Blackwell architecture (Compute Capability `sm_120`):

- **GPU**: NVIDIA GeForce RTX 5070 (12.82 GB VRAM)
- **CUDA Runtime**: 13.0
- **PyTorch**: 2.14.1+cu130 (with native Blackwell kernel support)

### Quick Setup

```powershell
# Activate dedicated virtual environment
.\.venv\Scripts\Activate.ps1

# Verify CUDA & GPU compatibility
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0)}')"
```

---

## Reproducing Manuscript Results

### 1. Multi-Method Stratified Benchmark (Table 2 & Figure 3)
Evaluates CG-HAF against Grad-CAM, Integrated Gradients, SmoothGrad, GCW, and CSM across 140 class-stratified unsegmented test lesions against official Philipp Tschandl dermatologist ground-truth masks:
```powershell
python run_journal_benchmarks.py
```

### 2. Adebayo Parameter Randomization Sanity Check (Table 3 & Figure 4)
Verifies that attribution degrades upon cascading model parameter randomization from classifier to patch projection:
```powershell
python run_adebayo_check.py
```

### 3. Fusion Weight ($\lambda$) Sensitivity Ablation (Table 4 & Figure 5)
Analyzes metric response across $\lambda \in [0.0, 1.0]$:
```powershell
python run_ablation_lambda.py
```

### 4. Multi-Center External Zero-Shot Generalization (Table 5 & Figure 6)
Evaluates generalization across 14,885 lesions from MSKCC and BCN_20000 registries with GPU Shades-of-Gray color constancy:
```powershell
python run_external_validation.py
```

---

## Diagnostic Classes

The model classifies dermatoscopic lesions into 7 diagnostic categories from the HAM10000 dataset:
1. `akiec`: Actinic Keratoses and Intraepithelial Carcinoma
2. `bcc`: Basal Cell Carcinoma
3. `bkl`: Benign Keratosis-like Lesions
4. `df`: Dermatofibroma
5. `mel`: Melanoma (malignant)
6. `nv`: Melanocytic Nevi (benign)
7. `vasc`: Vascular Lesions

---

## Citation & Authorship

If you find this work helpful in your research, please cite:

```bibtex
@article{mridul2026cghaf,
  title={Clinically-Guided Hybrid Attention Fusion for Explainable Skin Lesion Diagnosis: A Multi-Center Benchmark on Swin Transformer V2},
  author={Mridul, Md. Fahim Sarker and Islam, Nabila and Rayta, Rufaida Jaman and Uddin, Mohammad Shorif},
  year={2026}
}
```
