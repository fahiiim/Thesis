# Status snapshot (2026-12-21, 11:10). Check `scripts.phase status` and `runs/ledger.csv` for live state.

## Budget
About 3.7 of 60 GPU-h used. This includes the archived invalid runs and the debug runs.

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

## Paused by the user (2026-12-21, about 11:00)
The Phase 1 queue is held. The black-box learning-rate search is complete; the best values are Swin lr 1e-4 and ConvNeXt lr 1e-4. The GPU is idle. To resume:

```bash
.venv/bin/python -m scripts.phase run phase1 --keep-going
```

Remaining jobs, in order:
1. monet-pseudolabels.
2. smoke-scope-swin, smoke-scope-convnext, smoke-cbm-swin.
3. smoke-bcos-vit and smoke-pipnet-convnext. These are the first GPU runs of those baselines: check that
   the capture works and check peak memory.
4. hpo-scope-swin: default, align0.2, align0.05, concept1.0, res16.
5. hpo-bcos-vit, three learning rates.
6. hpo-pipnet-convnext, two learning rates.

About 3.4 GPU-h estimated.

Then:
- run `scripts.phase report phase1`;
- present the frozen hyperparameters to the user and get their decision;
- set PREREGISTRATION `Status: FROZEN`;
- start Phase 2.

## Open items
- Run `RUN_GPU_TESTS=1 pytest tests/test_compile_parity.py` once the GPU is free (it has never run).
- External cohorts (Derm7pt, PH2, DDI, PAD-UFES-20, BCN20000) need the user's manual access. They are
  needed by Phase 5, and Derm7pt also for concept labels.
- Not implemented yet:
  - AttnLRP neural map (Phase 6; check `lxt` Swin V2 support).
  - `scripts/make_paper_tables.py` (Phase 7).
- The user was told to check the CPU cooler or fan. Throttling costs about 3–4 minutes of start-up per run.
- Nothing is committed since `133f382`. Many files are modified or new. Commit only when asked, one commit
  per folder, with no co-author line.
