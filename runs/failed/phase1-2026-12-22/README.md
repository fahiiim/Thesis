# Failed / interrupted Phase 1 attempts, 2026-12-22 (kept for the audit trail; no results used)

GPU hours of every attempt stay in `runs/ledger.csv`.

- `smoke-scope-swin`, `smoke-scope-convnext`: CUDA-graph capture failed. `SCOPE.forward_all` built
  `torch.tensor(h*w, device=cuda)` (a host-to-device copy) inside the captured step. Fixed with a Python
  constant `math.log(h*w)`, which gives an identical value.
- `hpo-scope-swin-*` (5 runs): OOM in the eager artifact augmentation (`_segment_distance`, (B, 20, H, W)
  temporaries) next to the 7.65 GiB CUDA-graph pool. Fixed by taking the minimum over 4 segments at a time,
  which is bit-identical.
- `smoke-pipnet-convnext`: OOM when stage 4 (whole backbone trainable) started at 32 image pairs. The batch
  was re-measured; see PREREGISTRATION.md § Deviations.
- `hpo-bcos-vit-lr5e-05`: stopped by hand at epoch 4 (104 s) so the fixes above could be validated first.
  The ledger row for it was written by hand.
- `second-stop/hpo-scope-swin-align0.2`: stopped by hand after epoch 1 (74 s). The SCOPE HPO was running at
  the base backbone lr 5e-5, but the shared recipe uses the tuned 1e-4 (black-box search), so the SCOPE HPO
  was restarted at 1e-4. The ledger row was written by hand.
