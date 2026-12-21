# Invalid runs (kept for the audit trail; never used for results)

Trained on 2026-12-20 with the whole Swin V2-B / ConvNeXt-B backbone compiled as one `torch.compile` graph.
With torch 2.11 that graph returned corrupted train-mode gradients (stage 1-2 attention gradients
10^3-10^6 x the eager values; forward passes and eval-mode gradients were correct), so after global-norm
clipping the networks barely learned (HAM10000 val balanced accuracy 0.16-0.20, macro AUROC ~0.55).
Eager training on the same data reached 0.55 after one short epoch.

Fix: `src.models.backbones.compile_blocks` (per-block regional compilation), verified against eager
(train-mode mean gradient cosine 0.81 vs 0.75 eager-vs-eager), `tests/test_compile_parity.py`, and a
fail-fast health check in `scripts/train.py` (gradient norm, validation AUROC after epoch 2).
GPU hours spent on these runs remain in `runs/ledger.csv`.
