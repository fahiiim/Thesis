---
name: derm-xai-thesis
description: "Project guide for the dermatology XAI thesis repo. It covers SCOPE, an interpretable-by-design classifier; EG-HAF v3, a post-hoc saliency fusion; the B-cos / PIP-Net / CBM / post-hoc CBM baselines; and the phase-gated training pipeline under a 60 GPU-hour budget on an RTX 5070. Use it whenever you work in this repository or re-implement it: training, tuning, phase runs and gate reports, GPU utilisation, the data registry or leakage, XAI metrics, preregistration deviations, or progress updates. Use it even when the request only names a script (train.py, phase.py, run_xai_suite.py) or a dataset (HAM10000, ISIC 2019)."
---

# Dermatology XAI thesis: SCOPE + EG-HAF v3

The goal is a dermatology-only paper for a Q1 journal (MedIA / TMI / JBHI) with two contributions:
- **A. SCOPE**: concept maps feed an additive non-negative head. The explanation map sums exactly to the
  logit, so it is faithful by construction.
- **B. EG-HAF v3**: a learned evidence gate plus nested-grid rank anchoring. Exact projection keeps the
  neural map's top and bottom patch sets.

The paper claims Pareto-best faithfulness and clinical alignment across many datasets, and accuracy
non-inferior to a black box on the same backbone (margin 1.5 pts balanced accuracy). It does not claim to
"beat all XAI". The endpoints are:
- E1: faithfulness of SCOPE vs the best post-hoc method.
- E2: concept alignment.
- E3: accuracy non-inferiority.
- E4: shortcut detection.

Statistics: grouped paired bootstrap (2,000 draws), Holm correction within each endpoint family, and
Friedman/Nemenyi critical-difference plots.

## Read these when needed (do not load them all up front)
| File | Read it when |
|---|---|
| `references/design.md` | Changing or re-implementing models, losses, baselines, EG-HAF v3 or metrics |
| `references/pipeline.md` | Data, registry, splits, the trainer, the phase runner, gates, commands |
| `references/pitfalls.md` | Anything involving torch.compile, CUDA graphs, GPU use, memory or speed. Read it before editing `scripts/train*.py` |
| `references/status.md` | Resuming work: what is done, current results, what comes next |

## Rules that matter most
1. **Budget.** At most 60 GPU-h in total, counted as the wall-clock of GPU jobs in `runs/ledger.csv`.
   `python -m scripts.phase run` refuses to start when the estimate exceeds what is left. Never re-run
   finished jobs: a `done.json` means done.
2. **GPU use at or above 90%.** Training runs as one CUDA-graph-captured step, with per-block
   `torch.compile`. Never compile a whole backbone: on torch 2.11 that corrupted Swin V2 train gradients.
   See pitfalls.md.
3. **Phase gates.** Work phase by phase:
   - `python -m scripts.phase run phaseN`, then `python -m scripts.phase report phaseN`.
   - Stop for the user only at gates that need their decision: frozen hyperparameters, the preregistration
     freeze, failed checks.
4. **Leakage.** One global registry groups images by lesion, patient, ISIC id, SHA-256 and pHash. A group
   never spans two splits. External cohorts are frozen tests only.
5. **Preregistration.** Record every deviation from the plan with its date and reason in
   `PREREGISTRATION.md` § Deviations. Hyperparameters are frozen before the Phase 2 runs.
6. **Fair baselines.** Every model gets:
   - the same data and geometric augmentation;
   - logit-adjusted or balanced loss for class imbalance;
   - epoch selection on validation balanced accuracy;
   - a small validation learning-rate search.
7. **Data provenance.** Download only from official sources. Derm7pt, PH2, DDI, PAD-UFES-20 and BCN20000
   need manual access; the user does that.

## User preferences
- **Commits.** Never add Co-Authored-By or any Claude attribution. When pushing, make one commit per
  top-level folder. Commit only when asked.
- **Training updates every 30 minutes.** Four bullets:
  - done;
  - running, with GPU util %;
  - ETA for the current step;
  - next.

  Fix failures and low utilisation without waiting to be asked.
- **Quality.** Quality comes before speed, but never overspend the budget. Explain trade-offs briefly.
- **Processes.** Stop only processes you started, by task or process id. Do not change system or power
  settings.

## Everyday commands
```bash
.venv/bin/python -m scripts.phase status                 # jobs and GPU-h left
.venv/bin/python -m scripts.phase run phase1 --keep-going
.venv/bin/python -m scripts.phase report phase1          # -> reports/phase1.md
.venv/bin/python -m scripts.train --config configs/models/scope_swin.yaml --run-dir runs/adhoc/x --set optim.epochs=1 --max-steps 40 --limit 400
.venv/bin/python -m pytest -q tests                      # CPU, about 12 min
RUN_GPU_TESTS=1 .venv/bin/python -m pytest -q tests/test_graph_step.py tests/test_compile_parity.py
.venv/bin/python configs/phases/generate.py              # regenerate configs/phases/phase*.yaml (edit generate.py, not the yaml)
```
Run long jobs in the background and watch them with a log monitor that matches both
`Done in|Traceback|Error|failed|exit`. Training logs are in `runs/<phase>/<job>/train.log`; runner logs
are in `runs/<phase>/<job>.log`.

## Where things are
- `src/data/`: `registry.py` (grouping, splits, audit), `cache.py` (256 px uint8 memmap + mask bits),
  `loader.py` (GPU prefetch), `protocols.py` (ham / isic19 parts), `augment.py` (GPU augmentation and
  artifacts), `schema.py` (classes, the 20 concepts, constants).
- `src/models/`: `scope.py` (BlackBox, SCOPE, JointCBM, `build_model`), `backbones.py` (`build_backbone`,
  `compile_blocks`, `compile_model`), `losses.py`, `bcos_vit.py`, `pipnet.py`.
- `src/training/`: `common.py` (EMA, telemetry, ledger, metrics), `graph_step.py` (`CapturedStep`).
- `src/xai/`: `methods.py` (`METHODS`, `methods_for`), `fast.py` (FastModel), `egahf_v3.py`,
  `gated_fusion.py`, `csm_v2.py` (lesion prior).
- `src/phases/gates.py` holds the gate checks.
- `scripts/`:
  - `train.py` (all models), `train_pipnet.py`, `posthoc_cbm.py`;
  - `phase.py`, `prepare_data.py`, `build_prior_masks.py`, `pseudolabel_monet.py`;
  - `run_xai_suite.py`, `fit_gate.py`, `infer.py`.
- `configs/models/*.yaml` inherit `base.yaml`. Override keys with `--set dotted.key=value`.
- Legacy code from the earlier paper is in `legacy/`. Do not extend it.
