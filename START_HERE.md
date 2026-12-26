# Start here: phase-by-phase runbook (≤ 60 GPU hours on the RTX 5070)

The plan has 7 phases. Each one ends with `python -m scripts.phase report <phase>`, which writes
`reports/<phase>.md` with PASS/FAIL gate checks. Review it (and the logs in `runs/<phase>/`) before
starting the next phase. Every job is resumable: if anything stops, run the same command again.

```bash
source .venv/bin/activate
python -m scripts.phase status          # what is done, pending, and GPU hours left of 60
```

## Morning checklist (Phase 0, no GPU)

1. Environment (once): `bash scripts/setup_env.sh`
2. Open datasets (~13 GB; add `--isic2020` for +24 GB): `bash scripts/download_open_data.sh`
3. Request access to PH2, Derm7pt, DDI, PAD-UFES-20 and BCN20000 (links printed by the script).
   Phases 1–4 only need HAM10000, ISIC 2018 masks and ISIC 2019; the others are needed in Phase 5.
4. Optional end-to-end smoke test on synthetic images (5 minutes):
   ```bash
   python -m scripts.make_synthetic_data --out data/synthetic/raw
   python -m scripts.prepare_data --raw data/synthetic/raw --registry data/synthetic/registry \
       --cache data/synthetic/cache --allow-missing-required
   python -m scripts.train --config configs/models/scope_swin.yaml --run-dir runs/synthetic/scope \
       --set data.registry=data/synthetic/registry --set data.cache=data/synthetic/cache \
       --set optim.epochs=2 --set model.pretrained=false --phase synthetic
   ```
5. Build the registry, cache and CSM-v2 priors, then check the audit:
   ```bash
   python -m scripts.phase run phase0
   python -m scripts.phase report phase0      # reads data/registry/audit.md
   ```
   Re-run phase 0 after adding the external datasets. The split of HAM10000/ISIC 2019 groups does not
   change (same seed, same groups), but check `audit.md` again.

## Phases

| Phase | Command | GPU h | What to check in the report |
|---|---|---|---|
| 0 | `phase run phase0` | 0 | Audit PASS: official counts, no decode errors, one split per group, no shared ids across splits |
| 1 | `phase run phase1` | ~4.5 (9.9 used: lr-2e-4 checks, SCOPE head fix and residual sweeps) | Tests pass; ≥ 140 img/s at ≥ 90% utilisation; MONET AUROCs; HPO validation table (black boxes, SCOPE, B-cos, PIP-Net). Then freeze `PREREGISTRATION.md` (frozen 2026-12-23) |
| 2 | `phase run phase2` | ~5.1 (4.0 used incl. the gate follow-ups, done 2026-12-24) | Stable curves; SCOPE vs its black-box twin on validation (balanced BCTS); decision residual share; concept AUROC; B-cos, PIP-Net and post-hoc CBM baselines |
| 3 | `phase run phase3` | ~13 (6.6 used, done 2026-12-24) | Per-source and leave-one-source-out metrics; no diverged runs |
| 4 | `phase run phase4` | ~4.6 (3.1 used, done 2026-12-26) | All ablations finished; shortcut models flip ≥ 90% |
| 5 | `phase run phase5` | ~1.2 | Frozen external predictions for every model; excluded labels logged |
| 6 | `phase run phase6` | ~14.3 | No missing image × method cells; sanity checks; endpoints E1–E4 |
| 7 | statistics and paper (CPU) | 0 | Every table regenerates from the run directories |

Useful options: `--only <job> ...`, `--dry-run`, `--keep-going`. The runner refuses to start when the
estimated hours exceed what remains of the 60-hour budget (`runs/ledger.csv`).

## Still to implement before the phase that needs it

Interpretable baselines are in place:
- B-cos v2 ViT: `src/models/bcos_vit.py`.
- PIP-Net: `src/models/pipnet.py` and `scripts/train_pipnet.py`.
- Post-hoc CBM: `scripts/posthoc_cbm.py`.

Their recipes and deviations are in `PREREGISTRATION.md`.

- Phase 7: `scripts/make_paper_tables.py` has the classification, E3, E3 (secondary rule), leave-one-source-out
  and E1 sections; E2, E4, external, fairness and the critical-difference plots are still to add.

## Where things are

| Path | Contents |
|---|---|
| `src/data/` | dataset parsers, registry/grouping/splits/audit, memmap cache, GPU loader and augmentation |
| `src/models/scope.py` | black-box, SCOPE and joint CBM heads; `losses.py` objectives |
| `src/xai/methods.py` | attribution methods; `egahf_v3.py` nested rank anchoring and learned gate |
| `src/evaluation/suite.py` | localization, faithfulness (SRG, ROAD), concept IoU, max-sensitivity |
| `scripts/train.py` | resumable trainer (EMA, BF16, per-block compile, CUDA graphs, telemetry, ledger; checkpoint = lowest balanced val NLL) |
| `scripts/calibrate_runs.py` | balanced BCTS on each run's `cal` split (decision rule for E3) and plain BCTS (ECE/NLL) |
| `scripts/selection_analysis.py`, `scripts/scope_shares.py` | split-half comparison of checkpoint-selection rules; SCOPE residual and decision shares |
| `scripts/run_xai_suite.py` | resumable XAI benchmark (main, sanity, robustness, shortcut modes) |
| `configs/models/`, `configs/phases/` | model configs; generated job lists (`configs/phases/generate.py`) |
| `legacy/` | original CG-HAF runners and Kaggle notebooks (provenance only) |
