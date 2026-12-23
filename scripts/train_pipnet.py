"""PIP-Net training with the official recipe (github.com/M-Nauta/PIPNet, ``main.py`` and ``pipnet/train.py``),
using this project's data, evaluation and bookkeeping. ``scripts.train`` calls it for ``model.type: pipnet``.

Stages (epochs are counted per stage):

1. **Pretrain**, ``pipnet.pretrain_epochs``.
   - Only ConvNeXt stages 6-7 are trained.
   - Loss: alignment (weight epoch/P) + 5 x tanh.
   - The net learning rate follows a cosine to lr_block/100.
2. **Train**, ``optim.epochs``, with fresh optimizers.
   - Epochs 1..finetune_epochs train the classifier only, on the class loss.
   - Up to freeze_epochs, stages 6-7 + classifier train.
   - After that, everything trains.
   - Loss: 5 x alignment + 2 x tanh + 2 x class.
   - Net learning rate: cosine to lr_net/100. It advances only on steps that train the net.
   - Classifier learning rate: cosine with warm restarts (T_0 = 5 if epochs <= 30 else 10, floor 1e-3).
   - After every classifier step, the class weights shrink by 1e-3 and are clamped at 0.

Deviations from the official recipe (documented in PREREGISTRATION.md):
- Epoch counts are scaled to this project's budget.
- Geometry augmentation is the shared dermoscopy augmentation, so every model sees the same geometry.
- The class loss is logit-adjusted with the training prior, like every other model here (Menon et al., 2021).
- The epoch is selected on validation balanced accuracy, as for every other model.
- BF16 autocast is used in the backbone, with prototypes and losses in FP32.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train import (DEVICE, check_training_health, evaluate_selected, finish_run, load_data, predict)
from src.data.augment import AugConfig, prepare_pair
from src.data.schema import CONCEPTS
from src.models.backbones import compile_model
from src.models.pipnet import pipnet_losses
from src.models.scope import build_model
from src.training.common import (Stopwatch, Telemetry, atomic_torch_save, classification_metrics, selection_score,
                                 write_json)
from src.training.graph_step import CapturedStep

# trainable parameter parts per stage (official ``requires_grad`` settings, ConvNeXt branch)
TRAINABLE = {"pretrain": ("to_freeze", "to_train"), "finetune": ("classifier",),
             "freeze": ("to_freeze", "to_train", "classifier"),
             "full": ("backbone", "to_freeze", "to_train", "classifier")}
NET_PARTS = ("backbone", "to_freeze", "to_train")


def fit_pipnet(args, cfg: dict, run_dir, log) -> int:
    rt, o, pc = cfg["runtime"], cfg["optim"], cfg["pipnet"]
    seed = int(rt["seed"])
    d = load_data(cfg, args, log)
    rows, parts, classes, loader = d.rows, d.parts, d.classes, d.loader
    log_prior = d.log_prior if pc.get("logit_adjust", True) else torch.zeros_like(d.log_prior)

    model = build_model(cfg["model"], len(classes), len(CONCEPTS)).to(DEVICE, memory_format=torch.channels_last)
    pparts = model.param_parts()
    use_graph = bool(rt.get("cuda_graph", True))
    bs = int(o["batch_size"])  # image pairs per step: the network sees 2 * bs images
    eval_bs = int(rt.get("eval_batch", min(bs, 32)))
    spe = len(d.train_rows) // bs
    if args.max_steps:
        spe = min(spe, args.max_steps)
    n_pre, n_train = int(pc["pretrain_epochs"]), int(o["epochs"])
    n_ft, n_freeze = int(pc["finetune_epochs"]), int(pc["freeze_epochs"])
    lr_net, lr_block, lr_cls = float(o["lr_net"]), float(o["lr_block"]), float(o["lr_classifier"])
    t0_cls = 5 if n_train <= 30 else 10
    total_epochs = n_pre + n_train

    def stage_of(epoch: int) -> str:  # epoch counts over both stages, 1-based
        if epoch <= n_pre:
            return "pretrain"
        e = epoch - n_pre
        return "finetune" if e <= n_ft and n_pre > 0 else "freeze" if e <= n_freeze else "full"

    def make_optimizers(pretrain: bool) -> dict:
        def adam(groups):  # official: AdamW with weight decay 0 (= Adam)
            for g in groups:
                g["base_lr"], g["lr"] = g["lr"], torch.tensor(g["lr"], device=DEVICE)
            return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0, fused=True, capturable=True)
        net = adam([{"params": pparts["backbone"], "lr": lr_net, "name": "backbone"},
                    {"params": pparts["to_freeze"], "lr": lr_block, "name": "to_freeze"},
                    {"params": pparts["to_train"], "lr": lr_block, "name": "to_train"}])
        return {"net": net} if pretrain else {"net": net, "cls": adam([{"params": pparts["classifier"],
                                                                         "lr": lr_cls, "name": "classifier"}])}

    def cosine(base: float, floor: float, t: float, period: float) -> float:
        return floor + (base - floor) * (1 + math.cos(math.pi * min(t, period) / period)) / 2

    def set_lrs(optims: dict, stage: str, epoch: int, i: int) -> None:
        if stage == "pretrain":  # CosineAnnealingLR over all pretraining steps, eta_min = lr_block / 100
            t = (epoch - 1) * spe + i
            for g in optims["net"].param_groups:
                g["lr"].fill_(cosine(g["base_lr"], lr_block / 100, t, n_pre * spe))
            return
        e = epoch - n_pre
        net_steps = (max(0, e - 1 - (n_ft if n_pre > 0 else 0))) * spe + (i if stage != "finetune" else 0)
        for g in optims["net"].param_groups:  # CosineAnnealingLR over n_train * spe, advanced on net steps only
            g["lr"].fill_(cosine(g["base_lr"], lr_net / 100, net_steps, n_train * spe))
        t_cls = (e - 1 + i / spe) % t0_cls  # CosineAnnealingWarmRestarts(T_0, eta_min=1e-3), fractional epochs
        for g in optims["cls"].param_groups:
            g["lr"].fill_(cosine(g["base_lr"], 1e-3, t_cls, t0_cls))

    if rt.get("compile", True):
        compile_model(model)
    aug_cfg = AugConfig(**cfg.get("aug", {}))
    acc = {k: torch.zeros((), device=DEVICE) for k in ("_gsum", "_gmax", "align", "tanh", "cls")}
    align_w = torch.zeros((), device=DEVICE)  # pretraining ramps the alignment weight per epoch

    def make_step(stage: str, optims: dict):
        for name, ps in pparts.items():
            for q in ps:
                q.grad = None
                q.requires_grad_(name in TRAINABLE[stage])
        trained = [q for name in TRAINABLE[stage] for q in pparts[name]]
        w_tanh, w_cls = {"pretrain": (5.0, 0.0), "finetune": (0.0, 2.0)}.get(stage, (2.0, 2.0))
        stepped = [optims["net"]] if stage == "pretrain" else [optims["cls"]] if stage == "finetune" else \
            [optims["net"], optims["cls"]]

        def step(x1, x2, y):
            for opt in stepped:
                opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                proto = model.prototypes(torch.cat([x1, x2]))
            pooled, out = model.scores(proto, inference=False)
            align, tanh = pipnet_losses(proto, pooled)
            yy = torch.cat([y, y])
            cls = F.nll_loss(F.log_softmax(model.to_logits(out) + log_prior, dim=1), yy, ignore_index=-1)
            if stage == "pretrain":
                loss = align_w * align + w_tanh * tanh
            elif stage == "finetune":
                loss = w_cls * cls
            else:
                loss = 5.0 * align + w_tanh * tanh + w_cls * cls
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trained, float("inf")).detach()  # monitoring only (no clipping)
            acc["_gsum"].add_(gnorm)
            torch.maximum(acc["_gmax"], gnorm, out=acc["_gmax"])
            for opt in stepped:
                opt.step()
            if stage != "pretrain":  # official: shrink class weights by 1e-3 per step, keep them >= 0
                with torch.no_grad():
                    w = model.classification.weight
                    w.copy_(torch.clamp(w - 1e-3, min=0.0))
            for k, v in (("align", align), ("tanh", tanh), ("cls", cls)):
                acc[k].add_(v.detach())
            return loss.detach(), gnorm

        return CapturedStep(step, warmup=3, enabled=use_graph)

    select = rt.get("select_metric", "balanced_accuracy")  # frozen: balanced_nll (base.yaml)
    start_epoch, best, best_bal, history = 1, -np.inf, float("nan"), []
    optims = make_optimizers(pretrain=n_pre > 0)
    last = run_dir / "last.pth"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]
        resume_pretrain = stage_of(start_epoch) == "pretrain"
        optims = make_optimizers(pretrain=resume_pretrain)
        if resume_pretrain or state["stage"] != "pretrain":  # after pretraining the official code starts fresh
            for k, opt in optims.items():
                opt.load_state_dict(state["optim"][k])
                for g in opt.param_groups:  # the loaded lr tensors live on the CPU; set_lrs refills them
                    g["lr"] = torch.tensor(float(g["base_lr"]), device=DEVICE)
                for st in opt.state.values():
                    if torch.is_tensor(st.get("step")):
                        st["step"] = st["step"].to(DEVICE, torch.float32)
        torch.set_rng_state(state["rng_cpu"])
        best_bal = state.get("best_bal", best)
        log.info(f"Resumed from epoch {state['epoch']} (best {select} score {best:.4f}).")
    log.info(f"PIP-Net: {model.num_prototypes} prototypes, {n_pre} pretrain + {n_train} train epochs "
             f"(classifier-only {n_ft}, frozen backbone to {n_freeze}), {spe} steps of {bs} pairs, cuda_graph={use_graph}")

    checkpoint_every = 60.0 * float(rt.get("checkpoint_minutes", 10))
    last_saved, clock, tel = Stopwatch(), Stopwatch(), Telemetry(run_dir / "gpu_telemetry.csv")
    status, results, step_fn, current = "interrupted", {}, None, None
    try:
        with tel:
            for epoch in range(start_epoch, total_epochs + 1):
                stage = stage_of(epoch)
                if stage != current:
                    if stage != "pretrain" and current == "pretrain":
                        optims = make_optimizers(pretrain=False)  # official: new optimizers after pretraining
                    del step_fn
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    step_fn, current = make_step(stage, optims), stage
                    log.info(f"stage {stage}: training {', '.join(TRAINABLE[stage])}")
                if stage == "pretrain":
                    align_w.fill_(epoch / n_pre)
                model.train()
                gen = torch.Generator(DEVICE).manual_seed(seed * 1000 + epoch)
                order = np.random.default_rng(seed * 1000 + epoch).permutation(d.train_rows)
                for v in acc.values():
                    v.zero_()
                torch.cuda.synchronize()
                t0, seen = Stopwatch(), 0
                for i, batch in enumerate(loader.iterate(order, bs, drop_last=True)):
                    if i >= spe:
                        break
                    x1, x2 = prepare_pair(batch.images, batch.masks, aug_cfg, gen)
                    set_lrs(optims, stage, epoch, i)
                    loss, gnorm = step_fn(x1, x2, batch.y)
                    seen += 2 * len(batch.y)
                    if (i + 1) % 50 == 0:
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {i}: "
                                                     f"{ {k: float(v) for k, v in acc.items()} }")
                        log.info(f"epoch {epoch} step {i + 1}/{spe} loss {float(loss):.4f} "
                                 f"grad-norm {float(gnorm):.3g} {seen / t0.seconds():.1f} img/s")
                torch.cuda.synchronize()
                train_s, n_steps = t0.seconds(), max(1, min(i + 1, spe))
                row = {"epoch": epoch, "stage": stage, "train_seconds": train_s, "img_per_s": seen / max(train_s, 1e-6),
                       "loss_terms": {k: float(v) / n_steps for k, v in acc.items() if not k.startswith("_")},
                       "lr_net": float(optims["net"].param_groups[0]["lr"]),
                       "grad_norm_mean": float(acc["_gsum"]) / n_steps, "grad_norm_max": float(acc["_gmax"]),
                       "cuda_graph": step_fn.captured, "peak_mem_mib": torch.cuda.max_memory_reserved() / 2**20}
                with torch.no_grad():
                    w = model.classification.weight
                    row["classifier_nonzero"] = int((w > 0).sum())
                    row["prototypes_used"] = int((w > 0).any(0).sum())
                if stage != "pretrain":  # the classifier is untrained during pretraining
                    t_eval = Stopwatch()
                    pred = predict(model, loader, parts["val"], eval_bs, aug_cfg)
                    row["val_raw"] = classification_metrics(pred["logits"], rows.y.to_numpy()[parts["val"]], classes)
                    row["val_ema"] = row["val_raw"]  # no EMA in the official recipe
                    row["eval_seconds"] = t_eval.seconds()
                    score = selection_score(row["val_raw"], select)
                    if score > best:
                        best, best_bal = score, row["val_raw"]["balanced_accuracy"]
                        atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "weights": "raw",
                                           "val": row["val_raw"], "classes": classes, "concepts": CONCEPTS,
                                           "config": cfg}, run_dir / "best.pth")
                history.append(row)
                if epoch == total_epochs or stage_of(epoch + 1) != stage or last_saved.seconds() >= checkpoint_every:
                    atomic_torch_save({"model": model.state_dict(), "stage": stage,
                                       "optim": {k: opt.state_dict() for k, opt in optims.items()},
                                       "epoch": epoch, "best": best, "best_bal": best_bal, "history": history,
                                       "rng_cpu": torch.get_rng_state()}, last)
                    last_saved = Stopwatch()
                write_json(run_dir / "history.json", history)
                val = (f"val bal-acc {row['val_raw']['balanced_accuracy']:.4f} | best ({select}) bal-acc {best_bal:.4f}"
                       if "val_raw" in row else "pretraining")
                log.info(f"epoch {epoch}/{total_epochs} [{stage}] | {row['img_per_s']:.1f} img/s | "
                         f"align {row['loss_terms']['align']:.3f} tanh {row['loss_terms']['tanh']:.3f} "
                         f"cls {row['loss_terms']['cls']:.3f} | prototypes used {row['prototypes_used']} | {val} "
                         f"| mem {row['peak_mem_mib']:.0f} MiB")
                torch.cuda.reset_peak_memory_stats()
                if stage != "pretrain":
                    check_training_health(row, epoch - n_pre, permuted=cfg["data"].get("label_permutation_seed") is not None)
            results = evaluate_selected(model, run_dir, d, eval_bs, aug_cfg)
        status = "done"
    except KeyboardInterrupt:
        log.info("Interrupted; rerun the same command to resume from the last completed epoch.")
        raise
    except Exception:
        status = "failed"
        log.exception("Training failed")
        raise
    finally:
        finish_run(run_dir, args, clock.seconds(), status, results, best_bal, log, {"metric": select, "score": best})
    return 0
