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

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.augment import AugConfig, prepare
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import PROTOCOLS, ProtocolSpec, build_protocol, concept_targets
from src.data.registry import load_manifest
from src.data.schema import CONCEPTS, MASK_BIT_LESION
from src.models.losses import LossConfig, class_loss, concept_loss, pixel_concept_loss, scope_regularisers
from src.models.scope import build_model
from src.training.common import (EMA, ROOT, Stopwatch, Telemetry, atomic_torch_save, classification_metrics,
                                 concept_auroc, config_hash, env_info, file_sha256, ledger_append, load_config,
                                 seed_everything, set_dotted, telemetry_summary, write_json)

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
def predict(model, loader, rows_idx, batch_size, aug_cfg, seed=0):
    model.eval()
    logits, concepts, shares = [], [], []
    gen = torch.Generator(DEVICE).manual_seed(seed)
    for batch in loader.iterate(rows_idx, batch_size):
        x, _, _ = prepare(batch.images, batch.masks, False, aug_cfg, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_all(x)
        logits.append(out.logits.float().cpu())
        if out.concept_logits is not None:
            concepts.append(out.concept_logits.float().cpu())
        if getattr(model, "kind", "") == "scope":
            shares.append(model.residual_share(out, out.logits.argmax(1)).float().cpu())
    res = {"logits": torch.cat(logits).numpy()}
    if concepts:
        res["concept_logits"] = torch.cat(concepts).numpy()
    if shares:
        res["residual_share"] = torch.cat(shares).numpy()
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
    if "residual_share" in pred:
        frame["residual_share"] = pred["residual_share"]
    frame.to_parquet(path, index=False)


def param_groups(model, cfg):
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    groups = {("bb", True): [], ("bb", False): [], ("head", True): [], ("head", False): []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        part = "bb" if id(p) in backbone_ids else "head"
        groups[(part, p.ndim > 1)].append(p)
    o = cfg["optim"]
    return [{"params": ps, "lr": o["lr_backbone"] if part == "bb" else o["lr_head"],
             "weight_decay": o["weight_decay"] if decay else 0.0, "name": f"{part}_{'decay' if decay else 'nodecay'}"}
            for (part, decay), ps in groups.items() if ps]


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

    # ------------------------------------------------------------------ data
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
    loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE)
    train_rows = parts["train"]
    if "concept_train" in parts:
        train_rows = np.concatenate([train_rows, parts["concept_train"]])
    has_attr = torch.as_tensor(rows.get("has_attr_masks", pd.Series(False, index=rows.index)).fillna(False)
                               .to_numpy(bool))
    y_train = rows.y.to_numpy()[parts["train"]]
    counts = torch.as_tensor(np.bincount(y_train[y_train >= 0], minlength=len(classes)), dtype=torch.float32)
    log_prior = (counts.clamp_min(1) / counts.sum()).log().to(DEVICE)
    weights = (counts.clamp_min(1).rsqrt() / counts.clamp_min(1).rsqrt().mean()).to(DEVICE)
    log.info(f"protocol={spec} parts={{{', '.join(f'{k}: {len(v)}' for k, v in parts.items())}}}")
    log.info(f"train class counts {dict(zip(classes, counts.int().tolist()))}")

    # ------------------------------------------------------------------ model
    model = build_model(cfg["model"], len(classes), len(CONCEPTS)).to(DEVICE, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(param_groups(model, cfg), betas=(0.9, 0.999), fused=True)
    bs, epochs = int(o["batch_size"]), int(o["epochs"])
    steps_per_epoch = len(train_rows) // bs
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total, warm = epochs * steps_per_epoch, int(o.get("warmup_epochs", 1) * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    ema = EMA(model, o.get("ema_decay", 0.999))  # copy before compiling: the shadow must not share forward
    if rt.get("compile", True):
        model.backbone.forward = torch.compile(model.backbone.forward)
    aug_cfg = AugConfig(**cfg.get("aug", {}))
    loss_cfg = LossConfig(**cfg.get("loss", {}))
    shortcut = cfg.get("shortcut")  # Phase 4: {kind: ink, class: mel, prob: 1.0}

    start_epoch, best, history, step = 1, -1.0, [], 0
    last = run_dir / "last.pth"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema.shadow.load_state_dict(state["ema"])
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        start_epoch, best, history, step = state["epoch"] + 1, state["best"], state["history"], state["step"]
        torch.set_rng_state(state["rng_cpu"])
        log.info(f"Resumed from epoch {state['epoch']} (best val balanced accuracy {best:.4f}).")

    clock = Stopwatch()
    status = "interrupted"
    tel = Telemetry(run_dir / "gpu_telemetry.csv")
    try:
        with tel:
            for epoch in range(start_epoch, epochs + 1):
                model.train()
                gen = torch.Generator(DEVICE).manual_seed(seed * 1000 + epoch)
                order = np.random.default_rng(seed * 1000 + epoch).permutation(train_rows)
                sums: dict[str, float] = {}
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
                        kinds = [shortcut["kind"] if h else None for h in hit.tolist()]
                    x, mbits, art = prepare(batch.images, batch.masks, True, aug_cfg, gen, artifact_kinds=kinds)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_all(x)
                    terms = {"cls": class_loss(out.logits, batch.y, loss_cfg, log_prior, weights)}
                    if kind in ("scope", "cbm"):
                        terms["concept"] = loss_cfg.concept * concept_loss(out.concept_logits, batch.concepts, batch.concept_w)
                    if kind == "scope":
                        if loss_cfg.concept_pixel > 0:
                            ha = has_attr[torch.as_tensor(batch.rows)].to(DEVICE)
                            terms["pixel"] = loss_cfg.concept_pixel * pixel_concept_loss(out.concept_maps, mbits, ha)
                        reg = scope_regularisers(model, out, batch.y, mbits, art if not shortcut else torch.zeros_like(art), loss_cfg)
                        for name, w in (("align", loss_cfg.align), ("artifact", loss_cfg.artifact),
                                        ("sparsity", loss_cfg.sparsity), ("residual_l1", loss_cfg.residual_l1)):
                            if name in reg and w > 0:
                                terms[name] = w * reg[name]
                    loss = sum(terms.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {i}: "
                                                 f"{ {k: float(v) for k, v in terms.items()} }")
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), o.get("grad_clip", 1.0))
                    optim.step()
                    sched.step()
                    step += 1
                    ema.update(model, step)
                    seen += len(batch.y)
                    for k, v in terms.items():
                        sums[k] = sums.get(k, 0.0) + float(v.detach())
                    if (i + 1) % 50 == 0:
                        torch.cuda.synchronize()
                        log.info(f"epoch {epoch} step {i + 1}/{steps_per_epoch} loss {float(loss):.4f} "
                                 f"{seen / t0.seconds():.1f} img/s")
                torch.cuda.synchronize()
                train_s = t0.seconds()
                n_steps = max(1, min(i + 1, steps_per_epoch))
                row = {"epoch": epoch, "train_seconds": train_s, "img_per_s": seen / max(train_s, 1e-6),
                       "loss_terms": {k: v / n_steps for k, v in sums.items()},
                       "lr_backbone": optim.param_groups[0]["lr"],
                       "peak_mem_mib": torch.cuda.max_memory_reserved() / 2**20}
                for tag, net in (("raw", model), ("ema", ema.shadow)):
                    pred = predict(net, loader, parts["val"], 2 * bs, aug_cfg)
                    row[f"val_{tag}"] = classification_metrics(pred["logits"], rows.y.to_numpy()[parts["val"]], classes)
                chosen = max(("raw", "ema"), key=lambda t: np.nan_to_num(row[f"val_{t}"]["balanced_accuracy"], nan=-1))
                score = row[f"val_{chosen}"]["balanced_accuracy"]
                row["selected_candidate"] = chosen
                history.append(row)
                if score > best:
                    best = score
                    src = model if chosen == "raw" else ema.shadow
                    atomic_torch_save({"model": src.state_dict(), "epoch": epoch, "weights": chosen,
                                       "val": row[f"val_{chosen}"], "classes": classes, "concepts": CONCEPTS,
                                       "config": cfg}, run_dir / "best.pth")
                atomic_torch_save({"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                                   "optim": optim.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                                   "best": best, "history": history, "step": step,
                                   "rng_cpu": torch.get_rng_state()}, last)
                write_json(run_dir / "history.json", history)
                log.info(f"epoch {epoch}/{epochs} | {row['img_per_s']:.1f} img/s | val bal-acc raw "
                         f"{row['val_raw']['balanced_accuracy']:.4f} ema {row['val_ema']['balanced_accuracy']:.4f} "
                         f"| best {best:.4f} | mem {row['peak_mem_mib']:.0f} MiB")
                torch.cuda.reset_peak_memory_stats()

            # -------------------------------------------------------------- final evaluation
            best_state = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
            model.load_state_dict(best_state["model"])
            human = human_concept_mask(rows)
            results = {"selected_epoch": best_state["epoch"], "selected_weights": best_state["weights"]}
            for part, idx in parts.items():
                if part == "concept_train" or part.startswith("ext_"):
                    continue  # external cohorts are scored frozen in Phase 5 (scripts/infer.py)
                pred = predict(model, loader, idx, 2 * bs, aug_cfg)
                save_predictions(run_dir / f"preds_{part}.parquet", rows, idx, pred, classes)
                results[part] = classification_metrics(pred["logits"], rows.y.to_numpy()[idx], classes)
                if "concept_logits" in pred:
                    results[part]["concept_auroc_human"] = concept_auroc(
                        pred["concept_logits"], ctarget[idx], cweight[idx], CONCEPTS, human[idx])
                if "residual_share" in pred:
                    results[part]["residual_share_mean"] = float(pred["residual_share"].mean())
            write_json(run_dir / "metrics.json", results)
        status = "done"
    except KeyboardInterrupt:
        log.info("Interrupted; rerun the same command to resume from the last completed epoch.")
        raise
    except Exception:
        status = "failed"
        log.exception("Training failed")
        raise
    finally:
        seconds = clock.seconds()
        ledger_append(run_dir.name, args.phase, seconds, status)
        if status == "done":
            write_json(run_dir / "done.json", {
                "gpu_hours_this_attempt": seconds / 3600, "telemetry": telemetry_summary(run_dir / "gpu_telemetry.csv"),
                "best_sha256": file_sha256(run_dir / "best.pth"), "env": env_info(),
                "test": results.get("test", {}), "val_best": best,
                "smoke": bool(args.max_steps or args.limit),
            })
            log.info(f"Done in {seconds / 3600:.3f} GPU h. Test: bal-acc "
                     f"{results.get('test', {}).get('balanced_accuracy', float('nan')):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
