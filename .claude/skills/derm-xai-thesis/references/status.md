# Status snapshot (2026-12-23, 13:00). Check `scripts.phase status` and `runs/ledger.csv` for live state.

## Budget
9.9 of 60 GPU-h used on 2026-12-23 (`runs/ledger.csv`), including invalid, failed and debug runs.

## Done
- **Phase 0: PASS.**
  - Registry: 35,346 rows, 25,281 cached images, zero leakage, maximum group size 31.
  - ISIC 2019 sources: bcn 12,413, ham 10,015, msk 2,077, unknown 826.
  - ISIC 2019 split: train 16,453 / val 2,538 / cal 2,538 / test 3,802.
  - Priors: median IoU 0.751 over 12,606 images with expert masks.
- **Phase 1, done so far.** Unit tests pass (219 CPU). The black-box smoke runs and the learning-rate
  searches below are finished (HAM protocol, 20 epochs, CUDA-graph trainer).

  | Run | Best val balanced accuracy | Test balanced accuracy | GPU h |
  |---|---|---|---|
  | hpo-bb-swin-lr2.5e-05 | 0.7825 | 0.7574 | 0.50 |
  | hpo-bb-swin-lr5e-05 | 0.8104 | 0.7817 | 0.59 |
  | **hpo-bb-swin-lr0.0001** | **0.8183** | 0.8047 | 0.20 (resumed) |
  | hpo-bb-convnext-lr2.5e-05 | 0.7635 | 0.7035 | 0.27 |
  | hpo-bb-convnext-lr5e-05 | 0.7995 | 0.7357 | 0.27 |
  | **hpo-bb-convnext-lr0.0001** | **0.8065** | 0.7757 | 0.28 |

- **Baselines implemented and CPU-tested, not yet GPU-tested.**
  - B-cos ViT. Weights are verified: sha256 prefix a13c46397b.
  - PIP-Net. ConvNeXt-Tiny weights are cached.
  - Post-hoc CBM. It ran end to end on hpo-bb-swin-lr0.0001: val balanced accuracy 0.56 with only the 5
    ISIC 2018 concepts. MONET labels will add more.

## Phase 1: FROZEN on 2026-12-23. Phase 2 is ready but waits for the user's go-ahead
42/42 Phase 1 jobs are done; 9.9 of 60 GPU-h used. Frozen values are in the PREREGISTRATION table:
- black boxes: lr 2e-4;
- SCOPE: lr 1e-4, concept 1.0, concept_path 1.0, residual_logit 0.1, lr_additive 3e-3;
- CBM: lr 1e-4, lr_additive 1e-2;
- B-cos: lr 1e-4;
- PIP-Net: lr 5e-4.
All models select the checkpoint with the lowest balanced validation NLL, and make decisions with balanced
BCTS (`calibrate_runs`, the last job of phases 2–5).

Key Phase 1 findings:
- **SCOPE head-lr defect.** The concept weights W never learned at lr 3e-4: decision share 0.97–0.999. It is
  fixed with `lr_additive` plus the concept-path loss.
- **Selected SCOPE.** Val 0.804 (balanced BCTS), decision share 0.22. The no-penalty variant reaches 0.824
  with share 0.59; it is the Phase 2 sensitivity run `scope-swin-ham-nopen-s1`.
- **Selection noise.** Best-balanced-accuracy selection overstated its own score by 2.6 points; balanced NLL
  by 0.5 points.
- **Concepts alone (J = 0) with the fixed head:** val 0.78. Before the fix: 0.29.

The user asked to hold after the commits and to ask before starting Phase 2
(`phase run phase2 --keep-going`, about 5.1 GPU-h, about 5 h of wall time).

## Open items
- External cohorts (Derm7pt, PH2, DDI, PAD-UFES-20, BCN20000) need the user's manual access. They are
  needed by Phase 5, and Derm7pt also for concept labels.
- Not implemented yet:
  - AttnLRP neural map (Phase 6; check `lxt` Swin V2 support).
  - `scripts/make_paper_tables.py` (Phase 7).
- The user was told to check the CPU cooler or fan. Throttling costs about 3–4 minutes of start-up per run.
- The 2026-12-23 work is committed and pushed: 80 commits, at the user's request, with no co-author line.
  Commit only when asked. The default is one commit per folder unless the user names a count.
