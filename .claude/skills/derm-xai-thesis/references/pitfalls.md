# Pitfalls (learned the hard way; read before touching training code)

## 1. Whole-backbone torch.compile corrupts train gradients (torch 2.11 + cu128)
- **Symptom.**
  - Swin V2-B trained at chance: val balanced accuracy about 0.17, AUROC about 0.55, loss flat.
  - Gradients in stage 1–2 attention were 10³–10⁶× too large.
  - Global-norm clipping then cancelled the learning signal.
- **What was ruled out.**
  - It is not the cache: a fresh compile was also wrong.
  - It is not RNG: `fallback_random` was also wrong.
  - The forward pass is fine (eval cosine 0.9996).
  - A smaller graph (stem + stages 1–2) was correct.
- **Fix.** `compile_blocks(backbone)` compiles each residual block, merge and the final norm separately, with
  `module.compile(dynamic=False)` so `state_dict` keys are unchanged. Train cosine vs eager was 0.81, against
  0.75 for eager vs eager.
- **Model-specific compilation.** Models with their own layout define `compile_regions()`; `compile_model`
  dispatches to it.
- **Never compile a whole backbone again.** After touching compile code, run
  `RUN_GPU_TESTS=1 pytest tests/test_compile_parity.py`.
- **Compare against eager fp32, never eager bf16.** Swin V2's cosine attention makes eager bf16 train
  gradients noisy: cosine 0.91 to fp32, with the `logit_scale` gradient 4.7× off. So bf16-vs-bf16 parity
  "fails" (0.897) even though per-block compile is exact in fp32 (cosine 1.0000) and closer to fp32 in bf16
  (0.993). The whole-graph bug is bf16-only: whole-graph fp32 is exact, but whole-graph bf16 is at 0.67.
  `fallback_random` does align the stochastic-depth masks (the forward and backward RNG offsets are
  identical). The old "0.81 vs 0.75 eager-vs-eager" figures were measured with different masks.
- The invalid runs are archived in `runs/invalid/` (see its README) and their hours are kept in the ledger.

## 2. The CPU is the bottleneck, so capture the whole step as a CUDA graph
- The host is an i5-12400 that thermally throttles to about 800 MHz at 87–90 °C. Per-block compiled eager
  training reached only 25–37% GPU.
- `CapturedStep` (`src/training/graph_step.py`) captures forward + backward + clip + fused capturable AdamW
  + EMA. The result is about 270 img/s for Swin V2-B and about 340 img/s for ConvNeXt-B, at about 100% GPU.
- **Rules for code that runs inside a capture.** Anything that syncs breaks the capture or silently
  freezes values.
  - No `.item()`, `float(t)`, `.any()`/`.all()` in Python control flow, boolean-mask indexing, `nonzero`,
    or `.cpu()`.
  - No `torch.tensor(value, device=cuda)` inside the step. It is a host-to-device copy, and capture fails
    with "Cannot copy between CPU and CUDA tensors". Use Python constants (`math.log`) or cached device
    buffers. CPU tests never capture, so they miss this; only a GPU smoke run catches it.
  - Use masked means (`_masked_mean`) instead of filtering rows.
  - Learning rates are device tensors changed with `fill_()`. Python-float loss weights are baked into the
    graph, so use a tensor for anything that changes (for example PIP-Net's `align_w`).
  - Accumulators are preallocated and updated with in-place `add_`, and zeroed in place each epoch.
  - `torch._foreach_lerp_` with a tensor weight syncs. Use `_foreach_mul_` followed by `_foreach_add_`
    (this is how the EMA works).
  - Autocast needs `cache_enabled=False`. Call `zero_grad(set_to_none=True)` inside the captured function.
  - When the trainable parameters change (PIP-Net stages), build a new `CapturedStep` and set `p.grad = None`
    first.
- **Inputs.** Static input buffers are copied with `copy_()`. Keep batch shapes fixed: `drop_last=True` in
  training, and eval batches padded to `eval_bs` so compiled graphs do not recompile.
- **Start-up cost.** The first epoch includes about 3–4 minutes of CPU-bound Dynamo tracing and capture,
  even with a warm `.cache/inductor`. That is about 0.06 GPU-h per run and is counted in the ledger. A
  cooler CPU would recover it.

## 3. Memory (12 GB card)
- **Batch 48 at 224 px with bf16.** Swin V2-B peaks at 10.5 GB, ConvNeXt-B at 8.7 GB.
- **Eager vs compiled.** Eager Swin at batch 48 runs out of memory; use batch 24 for eager controls.
- **Running two GPU jobs at once.** Check `nvidia-smi` first. A second process can OOM a running
  training job.
- **PIP-Net.** 32 pairs ran out of memory in stage 4 (whole backbone trainable). 24 pairs peaks at
  8.7 GiB reserved (measured 2026-12-22), so the config uses 24. Stages 1–3 need only 3–4 GiB, so check
  memory at the *full* stage.
- **Eager code outside the graph shares what the graph pool leaves.** SCOPE's artifact augmentation
  made (B, 20, H, W) temporaries (~1 GB) and ran out of memory beside the 7.65 GiB Swin graph pool. Keep
  per-step eager work chunked.
- **Desktop apps share the card.** Xorg, a browser and Teams can hold about 0.7 GiB. A Swin run (10.5 GiB
  peak) then ran out of memory in its first evaluation at batch 48 (2026-12-23). The trainer now calls
  `torch.cuda.empty_cache()` before every evaluation and defaults `runtime.eval_batch` to min(batch, 32).

## 4. Data gotchas
- The ISIC 2018 Task 2 masks belong to ISIC_0000000–0016072 (2,593 of them are in ISIC 2019), not to
  HAM10000. They are borrowed as concept-only rows; see design.md.
- Concept-only rows have y = −1. Every class loss must mask them.
- Splits must not change when a dataset is added. `prepare_data` diffs against the previous assignment and
  fails the audit on any change.
- `build_prior_masks` needs OMP/OPENBLAS/MKL threads set to 1 before numpy is imported, otherwise it
  oversubscribes.
- scikit-learn 1.10 `LogisticRegression` has no `penalty` or `C` (they are deprecated or removed). Use
  `alpha` and `l1_ratio`.

## 4b. Analysis gotchas
- **SCOPE head learning rate (the big one).** Until 2026-12-23, W/V/b trained at lr_head 3e-4: W never
  left its init (0.127→0.137), and the **decision** residual share (class-centred) was 0.97–0.999. The plain
  share (0.85–0.93) hid this, because class-constant concept evidence inflates it. Fix: a separate no-decay
  group at `optim.lr_additive` (`model.additive_head()`, also for CBM's head). Always report
  `decision_residual_share`, and check W's spread across classes after any head change.
- **SCOPE residual share.** L1 on V is not scale-free: U grows while V shrinks. `loss.residual_logit`
  penalises the class-centred residual logits instead.
- **BCTS for balanced accuracy must be fitted with class-balanced NLL.** Plain NLL on the imbalanced `cal`
  split learns roughly log-prior biases, which pull argmax back to NV. `scripts/calibrate_runs.py` fits both
  versions: `bcts_bal` (decisions, endpoint E3) and `bcts` (ECE/NLL).

- **Runs are not bit-reproducible on this GPU.** The same seed and config diverge within the first 100 steps
  (PIP-Net Phase 1 vs Phase 2: val 0.806 vs 0.755). Compare models over seeds, never one run against one run.
- **Validation is optimistic after heavy tuning.** SCOPE beat the black box on validation (0.831 vs 0.818)
  and lost on test (0.731 vs 0.770); the untouched `cal` split agreed with test. Check `cal` (raw argmax on
  `preds_cal.parquet`) before trusting a validation win.
- **AUROC for SCOPE needs probabilities.** Its logits carry a large class-constant term, so one-vs-rest AUROC
  on a raw logit is wrong (0.85 vs 0.95). Use softmax, as `classification_metrics` does.
- **Balanced-NLL selection on ISIC 2019 picks epoch 3.** Validation NLL rises from epoch 4 (training loss
  ~0.03 by epoch 15), and SCOPE is still improving then. The secondary rule (`best_alt.pth`) exists for this;
  calibrate it with `calibrate_runs --suffix _alt` and read `paper/tables/e3_alt.md`.
- **Post-hoc CBM on ISIC 2019:** `concept_train` is empty (the ISIC 2018 attribute images are inside the
  protocol's splits); empty parts must be skipped before embedding.
- **Host RAM (15 GB) is the binding constraint, not only the GPU.** torch.compile spawns one compile worker per CPU
  core (~370 MB each, 12 cores); after a resume this exhausted RAM and Claude Code reaped the runner (2026-12-27).
  Start every runner with `TORCHINDUCTOR_COMPILE_THREADS=2`. A trainer killed this way writes no ledger row: charge it
  by hand from `gpu_telemetry.csv`.
- **XAI main mode memory:** the compiled FastModel pads every call to `--fast-chunk` images. 64 peaked at ~8.5 GiB in
  GradientSHAP and ran out of memory beside the eager model; 32 peaks at ~4.9 GiB and is faster (default now 32).
  Even at 32 the pool fragmented after RISE/LIME/Score-CAM and GradientSHAP ran out of memory again; the suite now
  empties the cache before each method, and Phase 6 runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (safe here: modules use `compile(dynamic=False)`, no CUDA graphs). GPU use then stays at 4-6 GiB.
  The real cause was a leak: `_Tap` registered a gradient hook (stored on the activation's C++ autograd node) whose
  lambda held the tap strongly, and the tap held the activation, an uncollectable cycle that kept the graph and the
  input gradient alive (~10 MB per Grad-CAM-family call, ~64 MB per batch). Fixed with a weak reference + clearing the
  tap; allocated memory now stays flat. Check with `XAI_MEM_DEBUG=1` (prints allocated/peak after each batch).
- **XAI host RAM**: the CPU pool (`--cpu-workers`, forkserver) costs ~370 MB private RAM per worker. 6 workers + the
  inductor compile worker + desktop apps left ~1.1 GB free (swap full) on 2026-12-28; default is now 2, and the last
  Phase 6 job ran with `TORCHINDUCTOR_COMPILE_THREADS=1` (no compile-worker process, ~356 MB saved; kernels come from
  the on-disk inductor cache), still at 100% GPU. Results do not depend on the pool size (pure per-image jobs).
- **AttnLRP check.** With every bias zeroed, CP-LRP input relevance sums exactly to the logit
  (`tests/test_attnlrp.py`); keep that test green after touching `src/xai/attnlrp.py`.

- **System RAM is 15 GB and shared.** On 2026-12-26 another program (~9.6 GB) triggered the out-of-memory
  killer, which chose a trainer (exit -9, no `finish_run`, no ledger row). Charge such runs by hand from
  `gpu_telemetry.csv` up to the kill time, move the partial run to `runs/failed/`, and re-run the job.
  `die_with_parent` (common.py) now stops the nvidia-smi sampler when its trainer dies.

- **XAI on a model with trainable weights runs out of GPU memory.** `load_run` (run_xai_suite) now freezes all
  parameters: attribution needs input gradients only (`tests/test_methods.py::test_frozen_weights_give_identical_maps`).

## 5. Process hygiene
- Long queues should use `phase run ... --keep-going`, so one failed baseline cannot stall the GPU.
- Stop only your own tasks, by task or process id. Pausing a run is safe: re-running the same command
  resumes from `last.pth`. You lose at most `checkpoint_minutes` (10) of work.
- Never edit a config under a run that already has `config.yaml`: the trainer refuses the mismatch. Use a
  new run directory, or delete the failed partial run.

## Paper build (Phase 7)
- E1 v1 results store the winner under `best_posthoc`, v2 under `best`; read both when counting winners.
- `\val` values may contain `$...$` (p-values such as `$10^{-30}$`): never put `\val{}` inside math mode.
- tectonic fetches missing TeX files over the network; on a DNS hiccup it silently drops them (e.g. size11.clo). Re-run
  when the log shows `failure fetching`.
- Inherited bib entries can be wrong: BCN20000 is Hernandez-Perez et al., Sci Data 11:641 (2024), not a 2022 article.
- Wide generated tables: wrap in `\fitwidth{}` (shrinks only); `\resizebox{\textwidth}` also enlarges small tables.
- Concept-map rows in the XAI shards use `concept_am_iou`, not `am_iou`.
