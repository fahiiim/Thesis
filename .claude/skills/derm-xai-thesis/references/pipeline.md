# Pipeline: data, trainer, phase runner, gates

## Environment
- Python 3.12 in `.venv`: torch 2.11 + cu128 (RTX 5070, sm_120, 12 GB), torchvision, scikit-learn 1.10,
  transformers (MONET), `bcos==0.1.3` and `einops` (B-cos).
- Setup script: `scripts/setup_env.sh`. Pin new dependencies in `requirements.txt`.
- Compile caches live in `.cache/inductor` and `.cache/triton`. `src/training/common.py` sets this with
  `setdefault`.

## Data (Phase 0, CPU)
1. Download the open data with `scripts/download_open_data.sh` into `data/raw/`: HAM10000, ISIC 2019
   (25,331 images), the ISIC 2018 Task 1/2 masks, and ISIC 2020. Manual-access sets go in the same folder.
2. Build the registry and cache with `python -m scripts.prepare_data [--allow-missing] [--skip isic2019]`.
   - **Registry** (`data/registry/`): manifest, groups, splits and `audit.md`/`audit.json`.
   - **Groups** are connected components over lesion id, patient id, canonical ISIC id, SHA-256, listed
     duplicate pairs and pHash ≤ `phash_max_dist`.
   - **Splits** are tiered: HAM10000 groups first, then ISIC 2019-only groups, each stratified by its own
     rows. Adding a dataset never changes the HAM split; the audit fails if any assignment changes.
     The HAM10000 split is 6,503 train / 1,005 val / 1,005 cal / 1,502 test (65/10/10/15).
   - **Cache** (`data/cache/`): `images_256.u8` and masks as an append-only memmap, with `cache_idx` per row.
3. Build lesion priors with `python -m scripts.build_prior_masks`: CSM-v2 → mask bit 6, multiprocess with
   BLAS threads set to 1. Median IoU against the expert masks is about 0.75.
4. MONET pseudo-labels (Phase 1, GPU): `python -m scripts.pseudolabel_monet`. Embeddings are incremental by
   cache index. Each concept is calibrated on human labels (held-out AUROC goes in
   `data/registry/monet_report.json`). Output columns are `p_*` and `pw_*`.

**Protocols** (`build_protocol`):
- `ham`: HAM10000 train/val/cal/test. External sets are `ext_isic2019_{bcn,msk,...}`, `ext_ph2`,
  `ext_derm7pt`, `ext_bcn20000`, `ext_pad_ufes20`, `ext_ddi`, `ext_isic2020`. Any group that was trained on
  is excluded from them.
- `isic19`: DX8, with `holdout_source` ∈ {ham, bcn, msk} for leave-one-source-out.

## Trainer (`scripts/train.py`; PIP-Net is dispatched to `train_pipnet.fit_pipnet`)
- `load_data` returns rows, parts, the GPU `MemmapLoader`, concept targets, `log_prior` and class weights.
- **Model setup.**
  - Build the model in channels_last.
  - Learning rates are device tensors: `set_lr(step)` fills them, so the graph is never re-captured.
  - `compile_model` is called on both the model and the EMA shadow.
- **`train_step`** does, in order: zero_grad(set_to_none) → autocast bf16 (`cache_enabled=False`) → loss
  terms → backward → clip (accumulates the pre-clip norm) → optim.step → EMA → in-place accumulators.
  `CapturedStep(train_step, warmup=3)` runs it eagerly 3 times, then captures it and replays it.
- **Host syncs.** The only one is a finite-loss check plus a log line every 50 steps.
- **Each epoch.**
  - Validate both raw and EMA weights; keep the better one in `best.pth`.
  - Save `last.pth` (model, EMA, optimizer, step, RNG) at the final epoch or every 10 minutes or more.
- **Health check.** Fail fast when the mean pre-clip gradient norm is above 1e3, or validation macro AUROC is
  below 0.60 after epoch 2. Label-permutation runs are exempt from the AUROC rule.
- **End of run.**
  - `evaluate_selected` writes `preds_<part>.parquet` and `metrics.json`.
  - `finish_run` appends to the ledger and writes `done.json`: GPU h, telemetry, sha256, env, test
    metrics.
- **Resume.** Re-running the same command resumes from `last.pth`. If the config differs, the run refuses:
  use a new `--run-dir`.
- **Run directory contents.** `config.yaml`, `train.log`, `history.json`, `gpu_telemetry.csv` (1 Hz),
  `best.pth`, `last.pth`, preds, metrics, `done.json`.

## Phase runner (`scripts/phase.py`, job lists from `configs/phases/generate.py`)
- **Job kinds.**
  - `train`: runs `scripts.train` with `--set` overrides. It is done when `done.json` exists.
  - `script`: done when the marker `runs/<phase>/_done/<name>` exists.
  - `pending`: not implemented yet.
- **Placeholders.** `{runs}`, `{phase}` and `{run:<phase>/<job>}`.
- **Options.** `--only`, `--dry-run`, `--keep-going` (use it for long queues), `--force-budget`.

| Phase | Content | Est. GPU h | Gate |
|---|---|---|---|
| 0 | Registry, cache, audit, priors | 0 | Audit PASS; zero cross-split overlap |
| 1 | Unit tests, MONET, smoke runs, HPO (bb, SCOPE, B-cos, PIP-Net) | ~4.5 | Tests pass; ≥ 140 img/s; MONET calibrated; hyperparameters frozen; PREREGISTRATION `Status: FROZEN` |
| 2 | HAM matrix: bb/SCOPE Swin ×3 seeds, ConvNeXt ×1, CBM ×3, B-cos, PIP-Net, post-hoc CBM | ~4.7 | Stable curves; SCOPE within 1.5 pts of its black-box twin on validation; concept AUROC |
| 3 | ISIC 2019 matrix + leave-one-source-out (bb/SCOPE Swin) + post-hoc CBM | ~13 | Per-source metrics; no diverged runs |
| 4 | 6 SCOPE ablations, label permutation, planted ink/ruler shortcuts | ~4.6 | Shortcut flip rate ≥ 90% |
| 5 | Frozen external inference (`scripts.infer`) + BCTS calibration | ~1.2 | Predictions for every model; frozen-only results kept separate |
| 6 | XAI suite, gate fitting, sanity, robustness, baseline XAI | ~14.3 | No missing image × method cells; E1–E4 computed |
| 7 | Statistics and paper (CPU) | 0 | Every number regenerates from the run directories |

The remaining buffer of about 8+ GPU-h covers reruns. Phase 8 (optional, only if under budget): DINOv2 ViT-B
and 384 px HAM runs.

## Tests (`tests/`)
CPU tests cover:
- SCOPE exactness, anchoring properties, registry leakage and protocol rules;
- metrics vs Quantus, augmentation, losses;
- baselines (`test_baselines.py`).

GPU tests need `RUN_GPU_TESTS=1`:
- `test_graph_step.py`: captured step == eager step.
- `test_compile_parity.py`: per-block compiled train gradients for Swin V2-B and ConvNeXt-B against an
  eager **fp32** reference: fp32 parity cosine > 0.999, bf16 cosine > 0.98 with per-tensor norm ratios
  0.5–2. Passed 2026-12-22.
