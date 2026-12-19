# Preregistration: SCOPE and EG-HAF v3 for dermatology

**Status: DRAFT.** After Phase 1, choose the hyperparameter values from `reports/phase1.md`, write them into
`configs/models/*.yaml`, change this line to `Status: FROZEN (<date>, <git commit>)` and commit before
running Phase 2. The Phase 1 gate checks for the word FROZEN.

## Hypotheses and primary endpoints

All comparisons use the same backbone, the same images, and the same target class (the model's
predicted class) for every attribution method. The test unit is the lesion group.

| ID | Endpoint | Comparison | Decision rule |
|---|---|---|---|
| E1 | Faithfulness: ROAD gap and blur SRG (16 px grid, 14 steps) | SCOPE intrinsic map vs. the best post-hoc method on the same SCOPE model and on the black-box twin | Superiority: lower 95% bound of the paired difference > 0 |
| E2 | Clinical alignment: concept-map AM-IoU vs. ISIC 2018 attribute masks; concept AUROC on Derm7pt test, PH2 and DDI (SkinCon) | SCOPE vs. joint CBM and post-hoc CBM | Superiority as in E1 |
| E3 | Balanced accuracy | SCOPE vs. black-box, same backbone and seed | Non-inferiority margin 1.5 percentage points (lower 95% bound of SCOPE − black-box > −1.5) on HAM test and ISIC 2019 test |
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
- Model selection: validation balanced accuracy only. Calibration and thresholds: `cal` only.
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
