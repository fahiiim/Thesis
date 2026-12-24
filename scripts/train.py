"""Resumable BF16 training for black-box, SCOPE and CBM models on one CUDA GPU.

    python -m scripts.train --config configs/models/scope_swin.yaml --run-dir runs/phase2/scope-swin-s1 \
        --set runtime.seed=1 --phase phase2

Re-running the same command after an interruption resumes from the last completed epoch
(``last.pth``). A finished run (``done.json``) is skipped. Every attempt is charged to
``runs/ledger.csv`` in GPU hours.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.augment import ARTIFACTS, AugConfig, prepare
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import PROTOCOLS, ProtocolSpec, build_protocol, concept_targets
from src.data.registry import load_manifest
from src.data.schema import CONCEPTS, MASK_BIT_LESION
from src.models.losses import LossConfig, class_loss, concept_loss, pixel_concept_loss, scope_regularisers
from src.models.backbones import compile_model
from src.models.scope import build_model
from src.training.graph_step import CapturedStep
from src.training.common import (EMA, ROOT, Stopwatch, Telemetry, atomic_torch_save, classification_metrics,
                                 concept_auroc, config_hash, env_info, file_sha256, ledger_append, load_config,
                                 seed_everything, selection_score, set_dotted, telemetry_summary, write_json)

DEVICE = torch.device("cuda:0")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--set", action="append", default=[], help="dotted.key=yaml_value override")
    p.add_argument("--phase", default="adhoc")
    p.add_argument("--max-steps", type=int, help="Stop each epoch after this many steps (smoke tests)")
    p.add_argument("--limit", type=int, help="Use at most this many rows per part (smoke tests)")
    return p.parse_args(argv)


def resolve_config(args) -> dict:
    cfg = load_config(args.config)
    for item in args.set:
        key, _, value = item.partition("=")
        set_dotted(cfg, key, yaml.safe_load(value))
    return cfg


def setup_logging(run_dir: Path) -> logging.Logger:
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(run_dir / "train.log"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def human_concept_mask(rows: pd.DataFrame) -> np.ndarray:
    return np.stack([rows.get(f"c_{c}", pd.Series(np.nan, index=rows.index)).notna().to_numpy() for c in CONCEPTS], 1)


@torch.inference_mode()
@torch.no_grad()
def predict(model, loader, rows_idx, batch_size, aug_cfg, seed=0):
    """Inference over rows. Every batch is padded to ``batch_size`` so a compiled backbone sees one shape
    (a short last batch would otherwise trigger a recompile); outputs stay on the GPU until the end."""
    model.eval()
    logits, concepts, shares, dshares = [], [], [], []
    gen = torch.Generator(DEVICE).manual_seed(seed)
    for batch in loader.iterate(rows_idx, batch_size):
        x, _, _ = prepare(batch.images, batch.masks, False, aug_cfg, gen)
        n = x.shape[0]
        if n < batch_size:
            x = torch.cat([x, x[-1:].expand(batch_size - n, -1, -1, -1)]).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_all(x)
        logits.append(out.logits[:n].float())
        if out.concept_logits is not None:
            concepts.append(out.concept_logits[:n].float())
        if getattr(model, "kind", "") == "scope":
            shares.append(model.residual_share(out, out.logits.argmax(1))[:n].float())
            dshares.append(model.decision_residual_share(out, out.logits.argmax(1))[:n].float())
    res = {"logits": torch.cat(logits).cpu().numpy()}
    if concepts:
        res["concept_logits"] = torch.cat(concepts).cpu().numpy()
    if shares:
        res["residual_share"] = torch.cat(shares).cpu().numpy()
        res["decision_residual_share"] = torch.cat(dshares).cpu().numpy()
    return res


def save_predictions(path: Path, rows: pd.DataFrame, idx: np.ndarray, pred: dict, classes: list[str]) -> None:
    sub = rows.iloc[idx]
    frame = pd.DataFrame({"image_id": sub.image_id.to_numpy(), "dataset": sub.dataset.to_numpy(),
                          "group_id": sub.group_id.to_numpy(), "source": sub.source.astype(str).to_numpy(),
                          "y": sub.y.to_numpy()})
    for i, c in enumerate(classes):
        frame[f"logit_{c}"] = pred["logits"][:, i]
    if "concept_logits" in pred:
        for k, c in enumerate(CONCEPTS):
            frame[f"clogit_{c}"] = pred["concept_logits"][:, k]
    for key in ("residual_share", "decision_residual_share"):
        if key in pred:
            frame[key] = pred[key]
    frame.to_parquet(path, index=False)


def param_groups(model, cfg):
    """Backbone and head groups (decay on matrices only). Models with an additive concept head (SCOPE, CBM)
    put its few evidence->logit weights in their own group at ``optim.lr_additive`` without weight decay."""
    o = cfg["optim"]
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    additive_ids = {id(p) for p in model.additive_head()} if hasattr(model, "additive_head") else set()
    groups = {("bb", True): [], ("bb", False): [], ("head", True): [], ("head", False): [], ("additive", False): []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in additive_ids:
            groups[("additive", False)].append(p)
            continue
        part = "bb" if id(p) in backbone_ids else "head"
        groups[(part, p.ndim > 1)].append(p)
    lr = {"bb": o["lr_backbone"], "head": o["lr_head"], "additive": o.get("lr_additive", o["lr_head"])}
    return [{"params": ps, "lr": lr[part], "weight_decay": o["weight_decay"] if decay else 0.0,
             "name": f"{part}_{'decay' if decay else 'nodecay'}"}
            for (part, decay), ps in groups.items() if ps]


GRAD_NORM_LIMIT = 1e3   # pre-clip global norm; healthy fine-tuning runs sit around 0.1-10
AUROC_FLOOR = 0.60      # validation macro AUROC after two epochs; chance is 0.5, a healthy run is > 0.85


def check_training_health(row: dict, epoch: int, permuted: bool) -> None:
    """Fail fast instead of spending GPU hours on a run that cannot learn (e.g. corrupted gradients).

    Label-permutation sanity runs are expected to stay at chance, so only the gradient check applies to them.
    """
    if row["grad_norm_mean"] > GRAD_NORM_LIMIT:
        raise FloatingPointError(f"Mean pre-clip gradient norm {row['grad_norm_mean']:.3g} in epoch {epoch} exceeds "
                                 f"{GRAD_NORM_LIMIT:g}: gradients are corrupted or diverging.")
    aurocs = [row[f"val_{t}"].get("macro_auroc_ovr", float("nan")) for t in ("raw", "ema")]
    auroc = max((a for a in aurocs if a == a), default=float("nan"))  # NaN-safe max
    if not permuted and epoch >= 2 and not auroc >= AUROC_FLOOR:
        raise RuntimeError(f"Validation macro AUROC {auroc:.3f} after {epoch} epochs is below {AUROC_FLOOR}: "
                           f"the model is not learning.")


def load_data(cfg: dict, args, log: logging.Logger) -> SimpleNamespace:
    """Protocol rows and parts, the GPU memmap loader, concept targets and train-class statistics."""
    registry = ROOT / cfg["data"]["registry"]
    manifest = load_manifest(registry)
    base = PROTOCOLS[cfg["data"]["protocol"]]
    kind = cfg["model"]["type"]
    spec = ProtocolSpec(base.name, base.dataset, base.label_space, cfg["data"].get("holdout_source"),
                        use_concept_train=kind in ("scope", "cbm") and cfg["data"].get("concept_train", True),
                        label_permutation_seed=cfg["data"].get("label_permutation_seed"))
    data = build_protocol(manifest, spec)
    rows, parts, classes = data.rows, dict(data.parts), spec.classes
    if args.limit:
        rng = np.random.default_rng(0)
        parts = {k: np.sort(rng.permutation(v)[: args.limit]) for k, v in parts.items()}
    if not cfg["data"].get("use_pseudo", True):  # ablation: human concept labels only
        rows = rows.drop(columns=[c for c in rows.columns if c.startswith(("p_", "pw_"))])
    ctarget, cweight = concept_targets(rows)
    if kind == "blackbox":
        cweight[:] = 0
    images, masks = open_cache(ROOT / cfg["data"]["cache"])
    has_attr = rows.get("has_attr_masks", pd.Series(False, index=rows.index)).fillna(False).to_numpy(bool)
    loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE,
                          has_attr=has_attr)
    train_rows = parts["train"]
    if "concept_train" in parts:
        train_rows = np.concatenate([train_rows, parts["concept_train"]])
    y_train = rows.y.to_numpy()[parts["train"]]
    counts = torch.as_tensor(np.bincount(y_train[y_train >= 0], minlength=len(classes)), dtype=torch.float32)
    log_prior = (counts.clamp_min(1) / counts.sum()).log().to(DEVICE)
    weights = (counts.clamp_min(1).rsqrt() / counts.clamp_min(1).rsqrt().mean()).to(DEVICE)
    log.info(f"protocol={spec} parts={{{', '.join(f'{k}: {len(v)}' for k, v in parts.items())}}}")
    log.info(f"train class counts {dict(zip(classes, counts.int().tolist()))}")
    return SimpleNamespace(rows=rows, parts=parts, classes=classes, kind=kind, loader=loader, train_rows=train_rows,
                           ctarget=ctarget, cweight=cweight, log_prior=log_prior, weights=weights)


def evaluate_selected(model, run_dir: Path, d: SimpleNamespace, eval_bs: int, aug_cfg: AugConfig,
                      ckpt: str = "best.pth", suffix: str = "") -> dict:
    """Score the selected checkpoint (best.pth) on every internal part and write per-case predictions.
    ``ckpt``/``suffix`` score another checkpoint into preds_<part><suffix>.parquet and metrics<suffix>.json."""
    rows, parts, classes, loader, ctarget, cweight = d.rows, d.parts, d.classes, d.loader, d.ctarget, d.cweight
    best_state = torch.load(run_dir / ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"])
    human = human_concept_mask(rows)
    results = {"selected_epoch": best_state["epoch"], "selected_weights": best_state["weights"]}
    for part, idx in parts.items():
        if part == "concept_train" or part.startswith("ext_"):
            continue  # external cohorts are scored frozen in Phase 5 (scripts/infer.py)
        pred = predict(model, loader, idx, eval_bs, aug_cfg)
        save_predictions(run_dir / f"preds_{part}{suffix}.parquet", rows, idx, pred, classes)
        results[part] = classification_metrics(pred["logits"], rows.y.to_numpy()[idx], classes)
        if "concept_logits" in pred:
            results[part]["concept_auroc_human"] = concept_auroc(
                pred["concept_logits"], ctarget[idx], cweight[idx], CONCEPTS, human[idx])
        for key in ("residual_share", "decision_residual_share"):
            if key in pred:
                results[part][f"{key}_mean"] = float(pred[key].mean())
    write_json(run_dir / f"metrics{suffix}.json", results)
    return results


def finish_run(run_dir: Path, args, seconds: float, status: str, results: dict, best: float,
               log: logging.Logger, select: dict | None = None) -> None:
    """Charge the attempt to the GPU ledger; for a finished run write done.json and the summary line."""
    ledger_append(run_dir.name, args.phase, seconds, status)
    if status == "done":
        write_json(run_dir / "done.json", {
            "gpu_hours_this_attempt": seconds / 3600, "telemetry": telemetry_summary(run_dir / "gpu_telemetry.csv"),
            "best_sha256": file_sha256(run_dir / "best.pth"), "env": env_info(),
            "test": results.get("test", {}), "val_best": best, "selection": select or {},
            "smoke": bool(args.max_steps or args.limit),
        })
        log.info(f"Done in {seconds / 3600:.3f} GPU h. Test: bal-acc "
                 f"{results.get('test', {}).get('balanced_accuracy', float('nan')):.4f}")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = resolve_config(args)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        print(f"{run_dir} is complete; skipping.")
        return 0
    saved = run_dir / "config.yaml"
    if saved.exists() and config_hash(yaml.safe_load(saved.read_text())) != config_hash(cfg):
        raise SystemExit(f"{saved} differs from the requested config. Use a new --run-dir.")
    saved.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = setup_logging(run_dir)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    rt, o = cfg["runtime"], cfg["optim"]
    seed = int(rt["seed"])
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if cfg["model"]["type"] == "pipnet":  # official two-stage PIP-Net recipe, same data / evaluation / bookkeeping
        from scripts.train_pipnet import fit_pipnet

        return fit_pipnet(args, cfg, run_dir, log)

    # ------------------------------------------------------------------ data
    d = load_data(cfg, args, log)
    rows, parts, classes, kind, loader, train_rows = d.rows, d.parts, d.classes, d.kind, d.loader, d.train_rows
    ctarget, cweight, log_prior, weights = d.ctarget, d.cweight, d.log_prior, d.weights

    # ------------------------------------------------------------------ model
    model = build_model(cfg["model"], len(classes), len(CONCEPTS)).to(DEVICE, memory_format=torch.channels_last)
    use_graph = bool(rt.get("cuda_graph", True))
    groups = param_groups(model, cfg)
    base_lrs = [float(g["lr"]) for g in groups]
    for g in groups:  # device-tensor learning rates: set between graph replays without recapturing
        g["lr"] = torch.tensor(float(g["lr"]), device=DEVICE)
    optim = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=True, capturable=True)
    bs, epochs = int(o["batch_size"]), int(o["epochs"])
    # eval batch defaults to 32: the training graph pool stays resident, and with ~0.7 GiB taken by the
    # desktop a batch-48 Swin eval ran out of memory (2026-12-23)
    eval_bs = int(rt.get("eval_batch", min(bs, 32)))
    steps_per_epoch = len(train_rows) // bs
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total, warm = epochs * steps_per_epoch, int(o.get("warmup_epochs", 1) * steps_per_epoch)

    def lr_factor(s: int) -> float:  # linear warm-up, then cosine to 1% (step s = optimizer steps completed)
        return (s + 1) / max(1, warm) if s < warm else \
            0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    def set_lr(s: int) -> None:
        for g, base_lr in zip(optim.param_groups, base_lrs):
            g["lr"].fill_(base_lr * lr_factor(s))
    ema = EMA(model, o.get("ema_decay", 0.999))  # copy before compiling: the shadow must not share forward
    if rt.get("compile", True):
        compile_model(model)  # per-block graphs, fixed shapes (whole-backbone graphs corrupt gradients)
        compile_model(ema.shadow)  # eval graphs are shared with the model (parameters are graph inputs)
    aug_cfg = AugConfig(**cfg.get("aug", {}))
    loss_cfg = LossConfig(**cfg.get("loss", {}))
    shortcut = cfg.get("shortcut")  # Phase 4: {kind: ink, class: mel, prob: 1.0}

    select = rt.get("select_metric", "balanced_accuracy")  # frozen: balanced_nll (base.yaml)
    start_epoch, best, best_bal, history, step = 1, -np.inf, float("nan"), [], 0
    # Secondary rule (sensitivity analysis, 2026-12-24): best validation balanced accuracy over (epoch, raw/EMA),
    # kept in best_alt.pth and scored at the end into *_alt files. The primary rule above is unchanged.
    best_alt = -np.inf
    last = run_dir / "last.pth"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema.shadow.load_state_dict(state["ema"])
        optim.load_state_dict(state["optim"])
        for g in optim.param_groups:  # checkpoints from the pre-graph trainer stored float lr / capturable=False
            g["capturable"] = True
            if not torch.is_tensor(g["lr"]):
                g["lr"] = torch.tensor(float(g["lr"]), device=DEVICE)
        for st in optim.state.values():
            if torch.is_tensor(st.get("step")):
                st["step"] = st["step"].to(DEVICE, torch.float32)
        start_epoch, best, history, step = state["epoch"] + 1, state["best"], state["history"], state["step"]
        ema.num_updates.fill_(step)  # the schedule is a function of ``step``; nothing else to restore
        if (run_dir / "best.pth").exists():  # best.pth may be newer than last.pth (checkpoints are time-throttled)
            saved = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
            best = max(best, selection_score(saved["val"], select))
            best_bal = float(saved["val"]["balanced_accuracy"])
        if (run_dir / "best_alt.pth").exists():
            best_alt = float(torch.load(run_dir / "best_alt.pth", map_location="cpu", weights_only=False)["val"]["balanced_accuracy"])
        torch.set_rng_state(state["rng_cpu"])
        log.info(f"Resumed from epoch {state['epoch']} (best {select} score {best:.4f}).")

    # Per-epoch validation logits of both candidates (raw, EMA): lets checkpoint-selection rules be compared on
    # split halves of val without touching test. Written every epoch, so it survives an interruption.
    val_epochs_path = run_dir / "val_epochs.npz"
    val_logits = dict(np.load(val_epochs_path)) if val_epochs_path.exists() else {}
    val_logits["y"] = rows.y.to_numpy()[parts["val"]]
    val_logits["group"] = pd.factorize(rows.group_id.to_numpy()[parts["val"]])[0]

    # ------------------------------------------------------------------ one training step (CUDA-graph capturable)
    acc = {"_gsum": torch.zeros((), device=DEVICE), "_gmax": torch.zeros((), device=DEVICE)}

    def train_step(x, mbits, art, y, concepts, concept_w, has_attr):
        optim.zero_grad(set_to_none=True)  # inside a capture: gradients are allocated in the graph pool
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = model.forward_all(x)
        terms = {"cls": class_loss(out.logits, y, loss_cfg, log_prior, weights)}
        if kind in ("scope", "cbm"):
            terms["concept"] = loss_cfg.concept * concept_loss(out.concept_logits, concepts, concept_w)
        if kind == "scope":
            if loss_cfg.concept_pixel > 0:
                terms["pixel"] = loss_cfg.concept_pixel * pixel_concept_loss(out.concept_maps, mbits, has_attr)
            if loss_cfg.concept_path > 0:
                terms["concept_path"] = loss_cfg.concept_path * class_loss(
                    model.concept_logits_only(out), y, loss_cfg, log_prior, weights)
            reg = scope_regularisers(model, out, y, mbits, art, loss_cfg)
            for name, w in (("align", loss_cfg.align), ("artifact", loss_cfg.artifact),
                            ("sparsity", loss_cfg.sparsity), ("residual_l1", loss_cfg.residual_l1),
                            ("residual_logit", loss_cfg.residual_logit)):
                if name in reg and w > 0:
                    terms[name] = w * reg[name]
        loss = sum(terms.values())
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), o.get("grad_clip", 1.0)).detach()
        acc["_gsum"].add_(gnorm)  # pre-clip global norm
        torch.maximum(acc["_gmax"], gnorm, out=acc["_gmax"])
        optim.step()
        ema.update(model)
        for k, v in terms.items():  # in-place device accumulators: no host sync, stable addresses for the graph
            if k not in acc:
                acc[k] = torch.zeros((), device=DEVICE)
            acc[k].add_(v.detach().float())
        return loss.detach(), gnorm

    step_fn = CapturedStep(train_step, warmup=3, enabled=use_graph)
    log.info(f"cuda_graph={use_graph} eval_batch={eval_bs}")

    checkpoint_every = 60.0 * float(rt.get("checkpoint_minutes", 10))  # last.pth is ~1.4 GB: time-throttled
    last_saved = Stopwatch()
    clock = Stopwatch()
    status, results = "interrupted", {}
    tel = Telemetry(run_dir / "gpu_telemetry.csv")
    try:
        with tel:
            for epoch in range(start_epoch, epochs + 1):
                model.train()
                gen = torch.Generator(DEVICE).manual_seed(seed * 1000 + epoch)
                order = np.random.default_rng(seed * 1000 + epoch).permutation(train_rows)
                for v in acc.values():
                    v.zero_()  # in place: the captured graph keeps writing to these tensors
                torch.cuda.synchronize()
                t0, seen = Stopwatch(), 0
                for i, batch in enumerate(loader.iterate(order, bs, drop_last=True)):
                    if i >= steps_per_epoch:
                        break
                    kinds = None
                    if shortcut:
                        target_c = classes.index(shortcut["class"])
                        hit = (batch.y == target_c) & (torch.rand(len(batch.y), generator=gen, device=DEVICE)
                                                       < shortcut.get("prob", 1.0))
                        kinds = torch.where(hit, ARTIFACTS.index(shortcut["kind"]), -1)  # device codes, no sync
                    x, mbits, art = prepare(batch.images, batch.masks, True, aug_cfg, gen, artifact_kinds=kinds)
                    if shortcut:
                        art = torch.zeros_like(art)  # planted-shortcut runs: no artifact-invariance target
                    set_lr(step)
                    loss, gnorm = step_fn(x, mbits, art, batch.y, batch.concepts, batch.concept_w, batch.has_attr)
                    step += 1
                    seen += len(batch.y)
                    if (i + 1) % 50 == 0:  # the only host sync: finite check + progress line
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {i}: "
                                                     f"{ {k: float(v) for k, v in acc.items()} }")
                        log.info(f"epoch {epoch} step {i + 1}/{steps_per_epoch} loss {float(loss):.4f} "
                                 f"grad-norm {float(gnorm):.3g} {seen / t0.seconds():.1f} img/s")
                torch.cuda.synchronize()
                train_s = t0.seconds()
                n_steps = max(1, min(i + 1, steps_per_epoch))
                row = {"epoch": epoch, "train_seconds": train_s, "img_per_s": seen / max(train_s, 1e-6),
                       "loss_terms": {k: float(v) / n_steps for k, v in acc.items() if not k.startswith("_")},
                       "lr_backbone": float(optim.param_groups[0]["lr"]),
                       "grad_norm_mean": float(acc["_gsum"]) / n_steps, "grad_norm_max": float(acc["_gmax"]),
                       "cuda_graph": step_fn.captured,
                       "peak_mem_mib": torch.cuda.max_memory_reserved() / 2**20}
                t_eval = Stopwatch()
                torch.cuda.empty_cache()  # return fragmented cached blocks; the graph pool is not touched
                for tag, net in (("raw", model), ("ema", ema.shadow)):
                    pred = predict(net, loader, parts["val"], eval_bs, aug_cfg)
                    row[f"val_{tag}"] = classification_metrics(pred["logits"], rows.y.to_numpy()[parts["val"]], classes)
                    val_logits[f"{tag}_e{epoch:03d}"] = np.asarray(pred["logits"], np.float32)
                np.savez(run_dir / "val_epochs.tmp.npz", **val_logits)
                (run_dir / "val_epochs.tmp.npz").replace(val_epochs_path)
                row["eval_seconds"] = t_eval.seconds()
                chosen = max(("raw", "ema"), key=lambda t: selection_score(row[f"val_{t}"], select))
                score = selection_score(row[f"val_{chosen}"], select)
                row["selected_candidate"] = chosen
                history.append(row)
                if score > best:
                    best, best_bal = score, row[f"val_{chosen}"]["balanced_accuracy"]
                    src = model if chosen == "raw" else ema.shadow
                    atomic_torch_save({"model": src.state_dict(), "epoch": epoch, "weights": chosen,
                                       "val": row[f"val_{chosen}"], "classes": classes, "concepts": CONCEPTS,
                                       "config": cfg}, run_dir / "best.pth")
                alt = max(("raw", "ema"), key=lambda t: selection_score(row[f"val_{t}"], "balanced_accuracy"))
                if selection_score(row[f"val_{alt}"], "balanced_accuracy") > best_alt:
                    best_alt = row[f"val_{alt}"]["balanced_accuracy"]
                    atomic_torch_save({"model": (model if alt == "raw" else ema.shadow).state_dict(), "epoch": epoch,
                                       "weights": alt, "rule": "balanced_accuracy", "val": row[f"val_{alt}"],
                                       "classes": classes, "concepts": CONCEPTS, "config": cfg}, run_dir / "best_alt.pth")
                if epoch == epochs or last_saved.seconds() >= checkpoint_every:
                    t_save = Stopwatch()
                    atomic_torch_save({"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                                       "optim": optim.state_dict(), "sched": None, "epoch": epoch,
                                       "best": best, "history": history, "step": step,
                                       "rng_cpu": torch.get_rng_state()}, last)
                    row["save_seconds"], last_saved = t_save.seconds(), Stopwatch()
                write_json(run_dir / "history.json", history)
                log.info(f"epoch {epoch}/{epochs} | {row['img_per_s']:.1f} img/s | eval {row['eval_seconds']:.0f}s | val bal-acc raw "
                         f"{row['val_raw']['balanced_accuracy']:.4f} ema {row['val_ema']['balanced_accuracy']:.4f} "
                         f"| best ({select}) bal-acc {best_bal:.4f} | mem {row['peak_mem_mib']:.0f} MiB")
                torch.cuda.reset_peak_memory_stats()
                check_training_health(row, epoch, permuted=cfg["data"].get("label_permutation_seed") is not None)

            # -------------------------------------------------------------- final evaluation
            torch.cuda.empty_cache()
            results = evaluate_selected(model, run_dir, d, eval_bs, aug_cfg)
            if (run_dir / "best_alt.pth").exists():
                try:  # secondary analysis only: a failure here must not cost the run
                    alt_res = evaluate_selected(model, run_dir, d, eval_bs, aug_cfg, "best_alt.pth", "_alt")
                    log.info(f"Secondary rule (best val bal-acc): epoch {alt_res['selected_epoch']} "
                             f"{alt_res['selected_weights']}, test bal-acc {alt_res['test']['balanced_accuracy']:.4f}")
                except Exception:
                    log.exception("Secondary-rule evaluation failed (primary results are unaffected)")
        status = "done"
    except KeyboardInterrupt:
        log.info("Interrupted; rerun the same command to resume from the last completed epoch.")
        raise
    except Exception:
        status = "failed"
        log.exception("Training failed")
        raise
    finally:
        finish_run(run_dir, args, clock.seconds(), status, results, best_bal, log,
                   {"metric": select, "score": best})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
