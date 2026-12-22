# Status snapshot (2026-12-22, 12:15). Check `scripts.phase status` and `runs/ledger.csv` for live state.

## Budget
6.54 of 60 GPU-h used (`runs/ledger.csv`), including the invalid, failed and debug runs.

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

## Phase 1 finished (2026-12-22, 12:10). Waiting at the gate for the user's decisions
26/26 jobs done. 6.54 of 60 GPU-h used. `reports/phase1.md` fails only on (a) the stale smoke-bb-swin
throughput record (12-20, pre-CUDA-graph trainer) and (b) the preregistration not yet frozen.

Best validation balanced accuracy (test in brackets; selection is on val only):
- **Black boxes:** Swin lr 1e-4 0.818 (0.805); ConvNeXt lr 1e-4 0.807 (0.776). Both optima are at the top of
  the grid {2.5e-5, 5e-5, 1e-4}.
- **SCOPE Swin** (lr 1e-4): concept1.0 0.828 (0.761), res16 0.816, align0.05 0.814, align0.2 0.808, default
  0.804; at lr 5e-5, default 0.802.
  - Late-epoch val means are 0.78–0.80, so most of these differences are noise.
  - residual_share ≈ 0.93 (align0.05: 0.85): the residual carries most of the logit.
  - Test macro-AUROC equals the black box (0.964–0.968), but argmax leans to NV (melanoma test recall
    0.50–0.69 vs 0.73).
- **B-cos:** lr 1e-4 0.757 (0.719), an interior optimum.
- **PIP-Net** (24 pairs): lr 5e-4 0.806 (0.737); lr 1e-4 0.776 (0.766).
- **MONET:** held-out AUROC pigment_network 0.74, dots_globules 0.63, the other 3 at chance; 15 concepts are
  uncalibrated (weight ≤ 0.2) until Derm7pt. concept_auroc is nan: no human concept labels on the test split.

Decisions to put to the user before the freeze:
- the frozen values (base lr_backbone 1e-4 for black box / SCOPE / CBM);
- black-box learning rate at the top of its grid;
- SCOPE residual share;
- a cal-split class-bias correction for all models;
- MONET uncalibrated weights / Derm7pt.

After approval: write the values into configs, set PREREGISTRATION `Status: FROZEN`, and start Phase 2.

## Open items
- External cohorts (Derm7pt, PH2, DDI, PAD-UFES-20, BCN20000) need the user's manual access. They are
  needed by Phase 5, and Derm7pt also for concept labels.
- Not implemented yet:
  - AttnLRP neural map (Phase 6; check `lxt` Swin V2 support).
  - `scripts/make_paper_tables.py` (Phase 7).
- The user was told to check the CPU cooler or fan. Throttling costs about 3–4 minutes of start-up per run.
- Nothing is committed since `133f382`. Many files are modified or new. Commit only when asked, one commit
  per folder, with no co-author line.
