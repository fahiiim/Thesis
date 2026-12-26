# Status snapshot (2026-12-26, 15:50): Phases 0-4 done, ISIC 2019 re-runs done. WAITING for the external
# datasets (user decision); no GPU work until they arrive.
Check `scripts.phase status` and `runs/ledger.csv` for live state.

## Budget
24.8 of 60 GPU-h used (`runs/ledger.csv`). Remaining plan estimates: Phase 5 1.3, Phase 6 14.3
(phases have run at ~50-55% of estimates).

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

- **Phase 4 (HAM10000): 19/19 jobs, gate PASS** (`reports/phase4.md`). Test balanced accuracy (raw, seed 1):
  ablations no-residual 0.757 (decision share 0), no-pseudo 0.743, no-artifact 0.737, no-align 0.733,
  signed-head 0.728, no-pixel 0.709 (full SCOPE seeds: 0.759/0.723/0.724); black box + artifact aug 0.788;
  label permutation bb 0.138 / SCOPE 0.119 (chance 0.143). Shortcuts (mel + ink/ruler): flip rate 1.0 for all four.
  Energy on the artifact (area: ink 0.048, ruler 0.062): SCOPE intrinsic 0.054 (ink) / 0.079 (ruler) vs best post-hoc
  GradientSHAP 0.096 / 0.300 (on the bb: AttnLRP 0.111 ink, GradientSHAP 0.231 ruler) -> E4 leans against SCOPE.

- **ISIC 2019 re-runs (user-approved 2026-12-26, done 15:20):** `bb-swin-isic19-s1-rerun` / `-s2-rerun` /
  `scope-swin-isic19-s1-rerun`. E3 under the secondary rule (`paper/tables/e3_alt.md`), Swin pooled: −1.36 pts
  [−3.36, +0.61] (primary rule: −4.5 [−6.8, −2.3]); non-inferiority still not shown. Run-to-run reproducibility
  (raw test bal-acc, original → re-run): bb s1 0.683 → 0.670, bb s2 0.659 → 0.631, SCOPE s1 0.615 → 0.614.

## Decisions 2026-12-26 (user; PREREGISTRATION)
- Phase 4 ran as frozen. After it: commits (80, no co-author), then ASK the user before the 3 ISIC 2019 re-runs
  (`<run>-rerun` jobs in phase3; secondary-rule analysis only; `make_paper_tables` reads them for `e3_alt` only).
- Phases 5–6 wait for the external datasets (PH2, Derm7pt, BCN20000, PAD-UFES-20, DDI).
- A second Claude session (Desktop, same name) drove the pipeline 11:27–11:41; it froze XAI model weights in
  `load_run` (GradientSHAP peak 11 GB -> 5.4 GiB) and added `die_with_parent` for the telemetry sampler. Only one
  session may drive the GPU queue: check `ListAgents` and running `scripts.phase` processes before starting one.

## Next
1. (done) ISIC 2019 re-runs + `make_paper_tables`.
2. Wait for the external datasets, then `prepare_data` (splits must not change), Phase 5, Phase 6. Before Phase 6,
   measure the main-mode input-gradient memory (FastModel pads to chunk=64).
3. Add E2/E4/external/fairness sections to `make_paper_tables.py` (E4 inputs: runs/phase4/shortcut-*/xai/).

## Open items
- Commit only when asked; never a co-author line. The 2026-12-24 round was 100 commits at the user's request.
- 30-minute update cron recreated 2026-12-26 (session-only; recreate in a new session).
- Disk cleanup 2026-12-26 (user request): `last.pth` deleted from every finished run, plus all checkpoints in
  runs/{invalid,failed,debug,superseded,synthetic,adhoc} (117 GB). Finished runs keep `best.pth`(+`best_alt.pth`)
  and predictions but can no longer be resumed or extended. Directory mtimes changed: find the active run by
  `ls -t runs/<phase>/*/train.log`, not `ls -td`. Next candidate if space is needed: Phase 1 best.pth (~14 GB).
- CPU throttling costs about 3–4 minutes of start-up per run.
- Splits must not change when a dataset is added (`prepare_data` fails the audit on any change).
- `build_prior_masks` needs OMP/OPENBLAS/MKL threads set to 1 before numpy is imported.
- scikit-learn 1.10 `LogisticRegression` has no `penalty` or `C`; use `alpha` and `l1_ratio`.
