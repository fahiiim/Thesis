# Status snapshot (2026-12-24, 17:30): PAUSED by the user after Phase 3. Resume with Phase 4.
Check `scripts.phase status` and `runs/ledger.csv` for live state.

## Budget
20.5 of 60 GPU-h used (`runs/ledger.csv`): phase1 8.76, phase2 3.99, phase3 6.59, debug/synthetic 1.1.
Remaining plan estimates: Phase 4 4.6, Phase 5 1.3, Phase 6 14.3 (phases have run at ~50-55% of estimates).

## Done
- **Phase 0: PASS.** Registry 35,346 rows, 25,281 cached images, zero leakage.
- **Phase 1: FROZEN 2026-12-23** (`PREREGISTRATION.md` table, commit b97370f).
- **Phase 2 (HAM10000): 22/22 jobs.** Gate FAIL only on the frozen ConvNeXt SCOPE (user: report as is).
  Gate decisions 2026-12-24 (PREREGISTRATION deviations): Swin SCOPE stays frozen; ConvNeXt SCOPE re-tuned on
  validation → lr_backbone 2e-4, lr_additive 1e-2 (`scope_convnext.yaml`, from Phase 3 on); PIP-Net 3 seeds.
- **Phase 3 (ISIC 2019): 23/23 jobs.** Gate FAIL on the validation non-inferiority check for every Swin pair
  (3–6 pts) and PASS for ConvNeXt (+0.5). Nothing decided yet: the user paused before reviewing it.
- **Results so far** (`paper/tables/*.md`, balanced-BCTS argmax, test):

  | | HAM10000 | ISIC 2019 |
  |---|---|---|
  | Swin black box / SCOPE (3 seeds) | 77.0 / 73.1 | 67.4 / 62.9 |
  | E3 Swin pooled (SCOPE − BB, 95% CI) | −3.9 [−7.1, −0.4] | −4.5 [−6.8, −2.3] |
  | ConvNeXt black box / SCOPE | 79.2 / 66.9 (frozen, untuned) | 66.3 / 67.3 (re-tuned) |
  | E3 ConvNeXt | −12.3 [−18.1, −6.9] | +0.9 [−2.1, +3.8] (lower bound misses −1.5) |

  Decision residual share: Swin SCOPE ≈ 0.29–0.30, re-tuned ConvNeXt SCOPE 0.17–0.19.
  Leave-one-source-out (SCOPE − BB on the held-out source): HAM −7.6, BCN +0.3, MSK +1.2 points.
- **Secondary checkpoint rule (2026-12-24, PREREGISTRATION):** the frozen rule (lowest balanced val NLL) picked
  epoch 3 on ISIC 2019 (NLL rises from epoch 4). `train.py` now also keeps `best_alt.pth` (best val balanced
  accuracy) → `preds_*_alt.parquet`, `calibration_alt.json`, table `e3_alt` (sensitivity only). Runs before
  `scope-swin-isic19-s2` (bb-swin-isic19-s1/s2, scope-swin-isic19-s1) have no `_alt` files.
- **Code 2026-12-24:** `src/xai/attnlrp.py` (AttnLRP for torchvision Swin V2, method `attnlrp`, Swin only);
  `src/evaluation/stats.py`; `scripts/make_paper_tables.py` (classification, e3, e3_alt, loso, e1);
  `calibrate_runs --suffix _alt`; post-hoc CBM skips empty parts (ISIC 2019 has no separate concept_train).

## Open questions for the user (ask when resuming)
1. Phase 3 gate review: Swin SCOPE fails validation non-inferiority on ISIC 2019; proceed to Phase 4 as frozen?
2. Re-run bb-swin-isic19-s1, bb-swin-isic19-s2 and scope-swin-isic19-s1 (~1.2 GPU-h) so the secondary-rule
   sensitivity analysis covers all three Swin seed pairs? (Asked 2026-12-24, not answered yet.)

## Next
1. `phase run phase4 --keep-going` (ablations, label permutation, planted shortcuts; ~4.6 h estimate).
2. Phase 5 needs the external datasets (Derm7pt, PH2, DDI, PAD-UFES-20, BCN20000), still not downloaded.
3. Phase 6 XAI (AttnLRP is in the default method list). Then add E2/E4/external/fairness sections to
   `make_paper_tables.py`.

## Open items
- Commit only when asked; never a co-author line. The 2026-12-24 round was 100 commits at the user's request.
- The 30-minute update cron was deleted when the user paused; recreate it when work resumes.
- CPU throttling costs about 3–4 minutes of start-up per run.
- Splits must not change when a dataset is added (`prepare_data` fails the audit on any change).
- `build_prior_masks` needs OMP/OPENBLAS/MKL threads set to 1 before numpy is imported.
- scikit-learn 1.10 `LogisticRegression` has no `penalty` or `C`; use `alpha` and `l1_ratio`.
