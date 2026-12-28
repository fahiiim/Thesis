# Preregistration: SCOPE and EG-HAF v3 for dermatology

**Status: FROZEN (2026-12-23, b97370f).** The hyperparameters chosen at the Phase 1 gate are in the table
below and in `configs/models/*.yaml`. Any later change is recorded as a dated deviation at the end of this file.

## Frozen values (Phase 1 gate, 2026-12-23, chosen on HAM10000 validation only)

| Model | Backbone lr | Other frozen settings |
|---|---|---|
| Black box Swin V2-B / ConvNeXt-B | 2e-4 | head lr 3e-4, wd 0.05, 20 epochs, batch 48, EMA 0.999 |
| SCOPE (Swin V2-B; ConvNeXt-B in Phase 2) | 1e-4 | J = 32, concept 1.0, pixel 0.5, align 0.1 (16 px), artifact 0.2, sparsity 1e-4, residual_l1 1e-3, **concept_path 1.0, residual_logit 0.1**, lr_additive 3e-3 |
| SCOPE sensitivity (HAM, seed 1) | 1e-4 | as SCOPE, residual_logit 0 |
| SCOPE ConvNeXt-B from Phase 3 (re-tuned 2026-12-24) | 2e-4 | as SCOPE, lr_additive 1e-2 |
| Joint CBM (Swin V2-B) | 1e-4 | concept 0.5, lr_additive 1e-2 |
| B-cos ViT-c-B | 1e-4 | head lr 1e-3, wd 0, bcos_bce |
| PIP-Net ConvNeXt-T | 5e-4 (net) | classifier lr 0.05, 24 pairs, 4 + 25 epochs |

All models: balanced-softmax / logit-adjusted class loss. Checkpoint chosen by the lowest class-balanced
validation NLL. Decisions use balanced BCTS fitted on `cal`.

Tuning evidence for SCOPE (val bal-acc after balanced BCTS / decision residual share):
- Selected (concept_path + residual_logit 0.1): 0.804 / 0.22.
- Without the penalty: 0.824 / 0.59.
- With the defective head: 0.831 / 0.999.
- Black box Swin at 2e-4: 0.824.

The selected setting gives up about 2 points of validation accuracy so that the named concepts carry most of
the decision. E3 (non-inferiority) is tested as preregistered and reported whatever the outcome. The
no-penalty sensitivity run shows the other end of the trade-off.

## Hypotheses and primary endpoints

All comparisons use the same backbone, the same images, and the same target class (the model's
predicted class) for every attribution method. The test unit is the lesion group.

| ID | Endpoint | Comparison | Decision rule |
|---|---|---|---|
| E1 | Faithfulness: ROAD gap and blur SRG (16 px grid, 14 steps) | SCOPE intrinsic map vs. the best post-hoc method on the same SCOPE model and on the black-box twin | Superiority: lower 95% bound of the paired difference > 0 |
| E2 | Clinical alignment: concept-map AM-IoU vs. ISIC 2018 attribute masks; concept AUROC on Derm7pt test, PH2 and DDI (SkinCon) | SCOPE vs. joint CBM and post-hoc CBM | Superiority as in E1 |
| E3 | Balanced accuracy of the balanced-BCTS argmax (temperature + class bias fitted on `cal` by class-balanced NLL; raw argmax secondary) | SCOPE vs. black-box, same backbone and seed | Non-inferiority margin 1.5 percentage points (lower 95% bound of SCOPE − black-box > −1.5) on HAM test and ISIC 2019 test |
| E4 | Shortcut detection: attribution energy on a planted artifact (ink, ruler) | All methods on the shortcut-trained models | Descriptive ranking plus paired differences vs. Grad-CAM |

Secondary endpoints: AM-IoU, saliency AUPRC, energy-in-mask and pointing against expert lesion masks
(always reported with the center-Gaussian control and off-center crops); off-grid SRG (28 px);
max-sensitivity; cascading randomisation Spearman correlation; label-randomisation; external balanced
accuracy, macro AUROC and melanoma sensitivity per cohort (frozen inference only); calibration (ECE,
Brier, NLL) after temperature/BCTS fitted on the `cal` split; fairness by Fitzpatrick type on PAD-UFES-20 and DDI.

EG-HAF v3 claims: exact preservation of every protected set on the 32/16/8 px grids (reported as the
fraction of certified maps), and the change in AM-IoU vs. its neural input at SRG non-inferiority
(margin 0.02 nats), with the gate fitted on validation images only.

## Data and splits

- Global registry with groups linked by lesion id, patient id, ISIC id, SHA-256, listed duplicates and
  pHash distance ≤ 2. Split seed 20261219; fractions train 0.65, val 0.10, cal 0.10, test 0.15 over
  groups containing HAM10000 or ISIC 2019 images, stratified by majority diagnosis.
- Model selection: validation only. The checkpoint is the (epoch, raw/EMA) pair with the lowest
  class-balanced validation NLL (frozen 2026-12-23; the Phase 1 tuning runs used balanced accuracy).
  Hyperparameters are chosen by validation balanced accuracy after balanced BCTS. Calibration and
  thresholds: `cal` only.
  Test and external cohorts are scored once per final model.
- External cohorts: any image whose group never touched a protocol's fitted splits. Derm7pt uses its
  official test indexes; its train/valid rows supply concept labels only.

## Analysis

- 2,000 paired bootstrap draws over lesion groups; 95% percentile intervals.
- Holm correction within each endpoint family (E1–E4) across datasets and backbones.
- Friedman test with Nemenyi critical-difference diagrams for the ranking across datasets.
- Primary backbone Swin V2-B with 3 seeds (seed variance reported); ConvNeXt-B 1 seed.
- XAI samples: up to 600 images per set (one per lesion group, class-stratified, seed 191);
  RISE, LIME and Score-CAM on 150–300 of them.
- Reporting follows CLAIM 2024 and TRIPOD+AI.

## Deviations

Record every deviation from this document here with its date and reason.

- **2026-12-20 — Data source of expert concept masks.** The ISIC 2018 Task 1/2 masks (2,594 images) are
  keyed to ISIC archive images ISIC_0000000–ISIC_0016072, not to HAM10000; 2,593 of them are part of the
  ISIC 2019 training set. For the HAM10000 protocol, SCOPE/CBM concept supervision therefore uses those
  attribute-labelled images *only where ISIC 2019's split puts them in train*, as concept-only rows (class
  label masked), and their lesion groups are removed from the HAM protocol's external ISIC 2019 sets for
  every model (black-box included), so all models are scored on identical external images.
- **2026-12-20 — Order of work.** ISIC 2019 downloads at ~0.45 MiB/s from this network (~5 h). Black-box
  tuning and black-box Phase 2 runs (which need no concept labels) run first; SCOPE/CBM tuning runs once
  ISIC 2019 is registered. Black-box hyperparameters are frozen before any black-box Phase 2 run and SCOPE
  hyperparameters before any SCOPE Phase 2 run; the endpoints, margins and analysis above do not change.
- **2026-12-20 — Splits are tiered by dataset** (HAM10000 groups first, then ISIC 2019-only groups), each
  stratified by its own rows, so the HAM10000 split is identical whether or not ISIC 2019 is registered.
  `prepare_data` compares every rebuild with the previous assignment and fails the audit on any change.
- **2026-12-20 — Batch size 48** (measured: Swin V2-B 268 img/s, ConvNeXt-B 315 img/s, both GPU-bound at
  89–100% utilisation); backbone learning-rate grid rescaled to {2.5e-5, 5e-5, 1e-4}. Hyperparameter search
  uses the full 20-epoch schedule instead of 10 epochs (same GPU cost at the measured throughput).
- **2026-12-20 — Compiled-training defect (no results affected).** Whole-backbone `torch.compile` (torch 2.11)
  returned corrupted train-mode gradients for Swin V2-B, so the first tuning runs could not learn. They are
  archived in `runs/invalid/` (with their GPU hours kept in the ledger) and rerun with per-block compilation,
  which matches eager gradients; every run now aborts if its gradient norm explodes or validation AUROC stays
  below 0.60 after two epochs (label-permutation sanity runs excepted).
- **2026-12-21 — CUDA-graph training step (no results affected).** The CPU of this machine is thermally
  limited, so per-block compiled training was CPU-bound (25–37% GPU). Each training step now runs as one
  captured CUDA graph: forward, backward, clipping, fused AdamW with device-tensor learning rates, EMA and
  loss accumulators. Equivalence with eager steps is tested in `tests/test_graph_step.py`. Throughput is now
  ~270 img/s for Swin V2-B and ~340 img/s for ConvNeXt-B, at ~100% GPU utilisation. `hpo-bb-swin-lr0.0001`
  was interrupted at epoch 7 by a reboot and resumed under this trainer.
- **2026-12-21 — B-cos baseline recipe.** The official B-cos v2 `vitc_b_patch1_14` ImageNet weights are used
  (sha256 prefix a13c46397b), fine-tuned with the B-cos recipe:
  - Input [x, 1−x].
  - BCE with uniform off-label targets 1/C.
  - No weight decay or dropout.
  - A new B-cos classifier and logit bias log(1/(C−1)).

  As for every model, the loss is logit-adjusted with the training class prior. The learning rate gets the
  same 3-point validation search as the black boxes (backbone {5e-5, 1e-4, 2e-4}, head 10×). Its explanation
  is the dynamic-linear contribution map W(x)ᵀx. This map is not exactly complete: the fixed positional
  embedding is not attributed (about 5–10% of the logit on random inputs).
- **2026-12-21 — PIP-Net baseline recipe.** PIP-Net is re-implemented from the official code (commit 12c4da7,
  `convnext_tiny_26`, 768 prototypes). The following are kept as in the official code:
  - Two-stage training with alignment and tanh losses and the log1p(out²) class loss.
  - Shrink-and-clamp class weights.
  - Adam without weight decay, lr 0.05 for the classifier.
  - The 0.1 inference threshold.

  Deviations:
  - Epochs are scaled from 10 pretrain + 60 train (3 classifier-only, backbone frozen to epoch 10) to
    4 + 25 (2 classifier-only, frozen to epoch 5), to fit the budget.
  - Batch is 32 pairs (64 images) instead of 64 pairs, for the 12 GB card.
  - Geometric augmentation is the shared dermoscopy augmentation, applied identically to both views. Each
    view gets its own colour jitter and a shift of up to 4 px (the official code uses TrivialAugment variants
    and an 8 px crop).
  - The class loss is logit-adjusted, as for every model.
  - The epoch is selected on validation, as for every model.
  - The backbone learning rate is chosen on validation from the two official values {1e-4, 5e-4}.
- **2026-12-22 — Compile-parity check uses an fp32 reference (no results affected).** The first GPU run of
  `tests/test_compile_parity.py` failed for Swin V2-B (gradient cosine 0.897 between eager bf16 and
  per-block compiled bf16). Diagnosis: with identical stochastic-depth masks, per-block compiled fp32
  gradients equal eager fp32 gradients exactly (cosine 1.0000, per-tensor norm ratios 0.998–1.001), and
  compiled bf16 is closer to the fp32 reference (cosine 0.993) than eager bf16 is (0.910; Swin V2's cosine
  attention makes bf16 `logit_scale` gradients noisy). The test now compares against eager fp32: exact
  fp32 parity (cosine > 0.999) and bf16 training precision (cosine > 0.98, every tensor's norm ratio within
  0.5–2). As a negative control, the whole-backbone compile that caused the 2026-12-20 defect fails the bf16
  check (cosine 0.67). Per-block training code is unchanged.
- **2026-12-22 — PIP-Net batch 24 image pairs (48 images per step) instead of 32.** The first GPU smoke run
  ran out of memory when the whole backbone became trainable (stage 4): at 32 pairs that stage needs more
  than 9 GiB live, plus the CUDA-graph pool, on a 12 GB card. Measured at 24 pairs through every stage, the
  peak is 8.7 GiB reserved; 28 pairs would leave under 1 GiB of headroom. 24 pairs gives the same 48 images
  per step as every other model. The backbone learning-rate search {1e-4, 5e-4} is unchanged.
- **2026-12-22 — Two memory and capture fixes for SCOPE (no results affected; outputs are identical).** Both
  were found in the first SCOPE GPU runs, which failed and are archived in `runs/failed/phase1-2026-12-22/`:
  - `log(h·w)` in the concept-logit pooling is now a Python constant. A device tensor built from a host
    value is illegal inside CUDA-graph capture.
  - The hair-artifact distance is reduced over 4 segments at a time (bit-identical), so its temporaries fit
    next to the CUDA-graph pool.
- **2026-12-22 — SCOPE tuning uses the tuned shared backbone learning rate (1e-4).** The shared recipe
  takes its backbone learning rate from the black-box search, where 1e-4 was best for both Swin V2-B and
  ConvNeXt-B. Because `base.yaml` is only updated at the freeze, the first SCOPE tuning run (default terms)
  trained at the untuned 5e-5 (best val balanced accuracy 0.802). It is kept as a learning-rate sensitivity
  point (`hpo-scope-swin-lr5e-05`). All SCOPE tuning runs (default, align, concept, residual) now use 1e-4,
  so the SCOPE terms are chosen at the learning rate SCOPE trains with. SCOPE gets no learning-rate search
  of its own; it inherits the black-box value, which is conservative for the non-inferiority endpoint.
- **2026-12-23 — Phase 1 gate decisions (user, before the freeze).**
  - **Learning-rate grid extended to 2e-4.** The best backbone learning rate was 1e-4, the top of the grid
    {2.5e-5, 5e-5, 1e-4}, for both black boxes and for SCOPE. Before freezing, 2e-4 is run for both black
    boxes and for the best SCOPE setting (concept weight 1.0): `hpo-bb-swin-lr0.0002`,
    `hpo-bb-convnext-lr0.0002`, `hpo-scope-swin-concept1.0-lr0.0002`.
  - **SCOPE residual sweep.** The residual channels carried 85–93% of the target logit in every SCOPE tuning
    run, so most of each explanation was not concept-based. L1 on V cannot fix this, because U can grow
    while V shrinks. A new penalty, `loss.residual_logit`, is added: L1 on the class-centred residual logits
    (mean_p U)·Vᵀ. It is invariant to that rescaling and to class-constant offsets that softmax ignores.
    At concept weight 1.0 and lr 1e-4 the sweep runs J = 0 (no residual) and penalty weights
    {0.03, 0.1, 0.3}. Selection rule for the frozen SCOPE setting: the lowest test-free residual share whose
    validation balanced accuracy (balanced BCTS) is within 1.5 points of the best SCOPE run, aiming for a
    share ≤ 0.5. If no setting reaches 0.5, the residual share is reported as a limitation.
  - **Class-bias correction for every model (primary decision rule for E3).** SCOPE and some baselines lean
    towards NV (melanoma test recall 0.50–0.69 against 0.73 for the Swin black box). Every model now gets
    the same correction: BCTS (temperature + per-class bias) fitted on the `cal` split by **class-balanced**
    NLL (class weights n / (C·n_c)), whose argmax suits balanced accuracy. A plain-NLL BCTS on the
    imbalanced `cal` split would move decisions back towards NV. Plain-NLL BCTS is kept for the calibration
    metrics (ECE, NLL). Raw-argmax results are reported as secondary. Implemented in
    `scripts/calibrate_runs.py`, run as the last job of phases 2–5.
  - **Training eval batch 32 and a cache release before each evaluation (no results affected).** The
    re-run of `smoke-bb-swin` ran out of memory in its first evaluation, because desktop applications held
    about 0.7 GiB next to a 10.5 GiB training peak. Per-image evaluation outputs do not depend on the batch.
  - **Smoke records refreshed.** The 2026-12-20 `smoke-bb-swin` and `smoke-bb-convnext` records predate the
    CUDA-graph trainer (5–11 img/s). They are moved to `runs/superseded/phase1/` and re-run with the current
    trainer so the throughput check measures it. Their GPU hours stay in the ledger.
- **2026-12-23 — SCOPE/CBM head learning-rate defect found and fixed; SCOPE re-tuned.**
  - **Finding.** A new metric, the *decision* residual share, measures the residual's share of the
    class-centred contributions; evidence equal for every class cannot change the softmax. It was 0.97–0.999
    in every SCOPE tuning run (plain share 0.73–0.93). The learned W was still at its initialisation
    (0.127–0.137, init 0.127), and the class biases stayed at about 0.
  - **Cause.** W, V and b trained at the shared head lr 3e-4. With Adam, 3,000 steps cannot move w_raw the
    O(1) it needs, while the 32×1024 residual conv takes over the decision. With J = 0 the same head reached
    only 0.47 val balanced accuracy (balanced BCTS). CBM's 20→7 concept→class layer has the same exposure.
  - **Fix.** These few weights now form their own no-decay group at `optim.lr_additive`, for SCOPE (W, V, b)
    and CBM (head). Sparsity is still the explicit L1 on W. This follows PIP-Net's official recipe, which
    trains its classifier at lr 0.05 for the same reason. Earlier runs are pinned to 3e-4 in the job list,
    so they regenerate as they ran.
  - **Re-tuning** at concept 1.0 and lr 1e-4: `lr_additive` {3e-3, 1e-2, 3e-2}; at 1e-2 also J = 0 and
    residual_logit 0.1; plus one CBM check at 1e-2. About 1.3 GPU-h.
  - **What it changes.** All earlier SCOPE tuning results describe a model whose concept head did not learn.
    They stay in the record as the defective-head reference. The frozen SCOPE setting will be chosen from
    the fixed-head runs by the rule above, with the decision residual share as the share criterion.
  - **Head-lr results and the concept-path loss (same day).** A faster head alone did not move the decision
    share: lr_additive 3e-3 gave 0.994, 1e-2 gave 0.982, and accuracy fell at 1e-2. Once the residual has
    solved the task, W gets no consistent gradient.
    - New option `loss.concept_path`: the class loss (same balanced softmax) is also applied to the
      concept-only logits (mean_p A)·Wᵀ + b.
    - Together with `loss.residual_logit`, the concept path must classify on its own, and the residual is
      charged for anything it adds.
    - Runs: concept_path 1.0 at lr_additive 3e-3 with residual_logit {0, 0.1, 0.3}. About 0.65 GPU-h.
- **2026-12-23 — Freeze decisions (user).**
  - SCOPE = concept_path 1.0 + residual_logit 0.1. The selection rule written above (lowest share within 1.5
    points of the best SCOPE run) would have picked the no-penalty run. The user chose the setting where
    concepts carry about 78% of the decision, and added the no-penalty variant at one seed in Phase 2 as a
    sensitivity analysis.
  - Checkpoints are chosen by the lowest class-balanced validation NLL. The split-half validation analysis
    over 15 runs (`scripts/selection_analysis.py`) measured how much each rule overstates its own score:
    best balanced accuracy 2.6 points, balanced NLL 0.5 points. Balanced NLL also scored best on held-out
    halves (0.759 vs 0.757).
  - Backbone learning rates are per model: each model uses its own validation-best value.
- **2026-12-24 — Phase 2 gate decisions (user).** Phase 2 ran as frozen (16/16 jobs, 2.76 GPU-h). The gate failed
  on one check: SCOPE on ConvNeXt, which inherited the Swin settings untuned, was 9.6 points below its black box
  on validation (balanced BCTS 0.715 vs 0.812).
  - The HAM10000 test scores were already written by the pipeline when the gate was reviewed. On test, Swin SCOPE
    is 3.9 points below the Swin black box (balanced BCTS, mean of 3 seeds: 0.731 vs 0.770; every seed lower).
    The `cal` split, which no choice ever used, agrees in direction (raw: 1.9 points lower). Validation had
    overstated SCOPE (0.831 vs 0.818), plausibly because about 20 SCOPE variants were compared on it in Phase 1.
  - Swin SCOPE stays frozen. The HAM10000 gap is reported as measured; ISIC 2019 (Phase 3) tests E3 afresh. No
    setting is changed in response to the test scores.
  - SCOPE on ConvNeXt is re-tuned on HAM validation only: lr_backbone {1e-4, 2e-4} x lr_additive {3e-3, 1e-2},
    seed 1, the frozen run being one cell. The cell with the best validation balanced-BCTS accuracy sets
    `scope_convnext.yaml` from Phase 3 on. The frozen HAM10000 run remains the reported HAM10000 result; the
    tuning runs are not scored on external cohorts.
    Result (validation balanced BCTS / decision residual share): lr_backbone 1e-4 + lr_additive 3e-3 (the frozen
    run) 0.715 / 0.52; 2e-4 + 3e-3 0.775 / 0.39; **2e-4 + 1e-2 0.812 / 0.19 (selected)**; 1e-4 + 1e-2 0.748 / 0.28.
    The ConvNeXt black box scores 0.812. Test scores of the tuning runs were not used.
  - PIP-Net on HAM10000 gets seeds 2 and 3 and is reported as a mean over 3 seeds. With identical settings its
    validation balanced accuracy was 0.806 in Phase 1 and 0.755 in Phase 2: runs are not bit-reproducible on this
    GPU (they diverge within the first 100 steps), and PIP-Net's validation curve swings 3-5 points per epoch.
  - Concept AUROC against human labels is not available on HAM10000 (no human concept labels). It is computed on
    Derm7pt and PH2 in Phase 5.
- **2026-12-24 — Secondary checkpoint rule (sensitivity analysis), declared after 2 of 17 ISIC 2019 runs.** On
  ISIC 2019 the validation NLL of both first runs rises from epoch 4 (training loss 0.03 by epoch 15), so the
  frozen rule (lowest balanced validation NLL) picked epoch 3 for both. On validation this costs the black box
  1 point against its best epoch (0.70 vs 0.71) and SCOPE 5 points (0.64 vs 0.69), because SCOPE learns more
  slowly. On HAM10000 the rule picked epochs 6–11.
  - The primary rule stays as frozen; E3 is decided by it.
  - From `scope-swin-isic19-s2` on, `scripts/train.py` also keeps the checkpoint with the best validation
    balanced accuracy (`best_alt.pth`, over epochs x {raw, EMA}) and scores it into `preds_<part>_alt.parquet` /
    `metrics_alt.json`. E3 under this rule is reported as a secondary sensitivity analysis. The Phase 1 split-half
    analysis is reported alongside: this rule overstates its own validation score by about 2.6 points.
  - PIP-Net (`train_pipnet.py`) is not covered; it is not part of E3.
- **2026-12-26 — Decisions after Phase 3 (user).**
  - Phase 4 runs as frozen: the Phase 3 gate's validation non-inferiority failures for Swin SCOPE (3–6 points)
    are reported as measured, as decided for HAM10000 at the Phase 2 gate.
  - The three ISIC 2019 runs that predate the secondary checkpoint rule (`bb-swin-isic19-s1`, `bb-swin-isic19-s2`,
    `scope-swin-isic19-s1`) are re-run with identical configs into `<run>-rerun`, after Phase 4. Only the
    secondary-rule analysis (`e3_alt`) reads them; the original runs remain the primary results. Their primary-rule
    scores give a run-to-run reproducibility check (training is not bit-reproducible on this GPU).
  - Phases 5–6 wait until the external cohorts (PH2, Derm7pt, BCN20000, PAD-UFES-20, DDI) are downloaded, so the
    frozen external inference and the XAI suite run once on every cohort.
  - `shortcut-ruler-scope-swin-ham` was killed at epoch 14 by the kernel's out-of-memory killer (11:18), when an
    unrelated program filled system RAM. The partial run is kept in `runs/failed/` and is not used; the job is
    re-run unchanged (started 11:27, before the ISIC 2019 re-runs). Its 0.14 GPU-h stay in the ledger (`failed-oom`).
  - Phase 4 finished as frozen (19/19 jobs, gate PASS; every shortcut model flips 100% of predictions). The user
    asked to be consulted before the ISIC 2019 re-runs start, so they wait for that permission. The shortcut XAI
    jobs charge their GPU time to `phase6` in the ledger (their command does not pass `--phase`); totals are unaffected.
- **2026-12-27 — External cohorts: provenance and label mapping (before any external scoring).**
  - PH2 and Derm7pt were downloaded by the user from third-party mirrors of the official releases (archive SHA-256
    prefixes 1896ba3a0d86f486 and e1c92eeef6bc2297). Both match the official composition: PH2 200 images (160 nevi, 40 melanomas)
    with `PH2_dataset.txt`; Derm7pt 1,011 cases / 2,013 images with `meta.csv` and the official split indexes.
    The paper states this provenance. BCN20000 (18,946 images) comes from the ISIC Archive (prefix 84b9c899844a91ee);
    ISIC 2020 comes from the ISIC bucket. PAD-UFES-20 (Mendeley Data, doi:10.17632/zr7vgbcyr2.1) blocks scripted
    downloads, so the user downloads it in a browser; its files are checked against the SHA-256 the Mendeley API lists.
  - BCN20000 in the ISIC Archive's hierarchical taxonomy: the class comes from `diagnosis_3` (`diagnosis_2` for
    vascular lesions). On the 12,413 images shared with ISIC 2019 this mapping agrees with every ISIC 2019 label.
    Melanoma metastasis (633), scar (314) and unlabelled images (1,156) are outside the 8-class label space, absent
    from ISIC 2019, and excluded from scoring.
  - The PH2 parser assumed one `||` cell per dermoscopic criterion; the official file separates the criteria with
    single `|` inside one cell. Fixed before any PH2 image was scored (`tests/test_sources.py`).
  - DDI (656 images, Stanford AIMI, downloaded by the user under its data-use agreement; SHA-256 prefix f9099a51fd451932).
    Concept labels come from SkinCon (official file `annotations_ddi.csv`, prefix a2f59194d8df8cc3). Only SkinCon
    concepts with an unambiguous counterpart are used: Erythema -> colour red (235 positive), Black -> colour black
    (29), White (hypopigmentation) -> colour white (22), on the 636 images not flagged 'Do not consider'. Brown
    (hyperpigmentation) is not used, as it does not separate light from dark brown; Blue and Gray have no positive.
    E2's DDI part therefore covers three colour concepts.
  - PAD-UFES-20 is dropped (user decision, 2026-12-27): Mendeley Data blocks scripted downloads and the user
    cannot download it. The smartphone cohort and the PAD-UFES-20 part of the fairness analysis are not reported;
    fairness by Fitzpatrick type uses DDI alone.
- **2026-12-27 — Phase 5 must not rescore internal parts.** `scripts/infer.py` re-predicted val/cal/test with the
  uncompiled model and overwrote the predictions written at the end of training (bf16 rounding differs between the
  compiled and eager paths: mean |logit difference| 0.004, 0.1–0.2% of test predictions flipped). Test sets are
  scored once per final model, so the end-of-training predictions stay canonical: they were restored from git for
  the 13 runs already processed, and `infer.py` now writes external cohorts only. Calibration is refitted on the
  restored `cal` predictions.
- **2026-12-27 — Paper framing and SCOPE-v2 (user decision after the Phase 2–5 results; declared before any v2 run).**
  - Framing: a preregistered multi-cohort evaluation of interpretable-by-design and post-hoc explanations in
    dermoscopy, with SCOPE and EG-HAF v3 evaluated under that protocol. SCOPE-v1 (the frozen model) stays the
    primary model for E1–E4; every v1 result is reported as measured.
  - Why v2: SCOPE-v1 learned its concepts mostly from MONET pseudo-labels whose quality was weak (held-out AUROC
    0.47–0.74 on the five ISIC 2018 attributes; the other concepts uncalibrated), because Derm7pt arrived after
    training. External concept AUROC was 0.58–0.67.
  - SCOPE-v2 and CBM-v2 differ from v1 only in concept supervision: (a) Derm7pt train+valid (616 cases, 12 human
    concepts) enter as concept-only rows (`concept_train`); (b) MONET pseudo-labels are recalibrated on the same
    human training labels (ISIC 2018 attributes on train rows + Derm7pt train/valid). PH2, DDI/SkinCon and the
    Derm7pt test split are never used for training or calibration. Configs, seeds 1–3, protocols (HAM10000, ISIC
    2019), selection rule (balanced NLL; best balanced accuracy as secondary) are unchanged. Runs go to
    `runs/phase2b/` (`scope-swin-<p>-v2-s<n>`, `cbm-swin-<p>-v2-s<n>`).
  - v2 endpoints: E2 (concept AUROC on Derm7pt test, PH2, DDI) SCOPE-v2 vs CBM-v2, Holm over cohorts x protocols;
    E3 SCOPE-v2 vs the existing black boxes (same seeds, margin 1.5); external cohorts as in Phase 5. SCOPE-v1 vs
    SCOPE-v2 is reported descriptively.
  - Ablations move to v2 with three seeds each (no-residual, no-pixel on HAM10000), replacing the one-seed v1
    ablations as the ablation evidence (v1 ablations stay reported as exploratory).
  - Phase 6 additionally scores SCOPE-v2 seed 1 (HAM10000) with the same trimmed XAI protocol (E1 secondary).
  - v1 reproducibility: v1 runs were trained on the registry state now kept in `data/registry_v1` (before the
    external cohorts and the MONET recalibration); the image cache only grew, so its indices are unchanged.
- **2026-12-27 — Phase 6 scope trimmed (user decision).** At the measured cost (~50 s per 8 images) the planned
  Phase 6 needed ~35 GPU-h of the 33.8 left. Test sets keep 600 images; external cohorts are capped at 300 (within
  "up to 600"); ISIC 2019-BCN is dropped for HAM10000 models (the same BCN images as BCN20000); patch flipping uses
  the blur baseline only (E1 is defined on blur; the mean baseline was no endpoint). The 28-px blur SRG stays.
- **2026-12-28 — Phase 6 results and E4 for SCOPE-v2 (declared before the runs).** Phase 6 passed (23/23). E1
  failed for SCOPE-v1 (intrinsic map superior in 0/52 comparisons); SCOPE-v2's intrinsic map was less faithful than
  v1's (descriptive, as declared). E4 so far covers SCOPE-v1 only, while the paper leads with SCOPE-v2's concept
  results. Added (secondary, exploratory): the two planted-shortcut models (ink, ruler on melanoma, probability 1.0,
  artifact augmentation off) retrained as SCOPE-v2 (same v2 data and config, seed 1, HAM10000) and audited with the
  Phase 4 shortcut protocol (`runs/phase4b/`). Success criterion and analysis are unchanged from E4: flip rate >= 0.9
  confirms the shortcut was learned; energy on the artifact is compared with its area. The v1 black-box shortcut
  models stay the reference. Estimated 0.8 GPU-h of the 10.6 left.
- **2026-12-28 — Phase 7 reporting additions (descriptive unless stated).** EG-HAF v3 vs its neural input (paired
  AM-IoU and SRG per cohort, Holm over cohorts; the method's own claim), an XAI leaderboard per model, Friedman /
  Nemenyi critical-difference ranks across cohorts (preregistered), the sanity and robustness summaries, and E1 for
  SCOPE-v2. Faithfulness with the LIME/RISE winners removed (best non-perturbation map) is reported as exploratory
  because perturbation methods share the metrics' mechanism; the preregistered E1 stays primary.
- **2026-12-28 — E2 spatial part, empty maps and ablation table (reporting; no analysis changed).** E2 names
  concept-map AM-IoU for SCOPE vs the joint and post-hoc CBMs, but neither CBM produces concept maps, so the
  spatial part is reported for SCOPE alone (SCOPE-v2 vs SCOPE-v1, paired, on the MSK images that have ISIC 2018
  attribute masks; descriptive). The concept-AUROC part of E2 is unchanged. Two descriptive summaries are added:
  the share of each interpretable model's own maps that are constant over the image (found while drawing the
  figures: SCOPE's rectified map is empty on 48-54% of DDI images), and one ablation table with paired bootstrap
  intervals (v2 ablations with 3 seeds as declared on 2026-12-27; v1 ablations at one seed, exploratory).
