"""Phase 6: resumable attribution benchmark for one trained run.

    python -m scripts.run_xai_suite --run-dir runs/phase2/<job> --sets test ext_ph2 ext_derm7pt --per-set 600
    python -m scripts.run_xai_suite --run-dir ... --mode sanity      # cascading parameter randomisation
    python -m scripts.run_xai_suite --run-dir ... --mode robustness  # max-sensitivity
    python -m scripts.run_xai_suite --run-dir ... --mode shortcut --artifact ink   # planted-shortcut audit

The image selection (one image per lesion group, stratified by class, fixed seed) is frozen in
``xai/selection_<mode>.csv`` on the first call. Results are appended per batch to parquet shards;
re-running skips (image, set) pairs already scored. Maps are cached at 56x56 float16.
"""

from __future__ import annotations

import argparse
import os
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr

from src.data.augment import AugConfig, prepare
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import PROTOCOLS, ProtocolSpec, build_protocol, concept_targets
from src.data.registry import load_manifest
from src.data.schema import CONCEPT_INDEX, CONCEPTS, ISIC18_ATTR_TO_CONCEPT, ISIC18_ATTRIBUTES, MASK_BIT_LESION
from src.evaluation.suite import concept_iou, faithfulness, localization, max_sensitivity, road
from src.models.scope import build_model
from src.training.common import ROOT, Stopwatch, ledger_append, write_json
from src.xai.csm_v2 import ClinicalSaliencyMaskV2
from src.xai.egahf_v3 import EvidenceGatedFusionV3, preserved
from src.xai.gated_fusion import DEFAULT_CLASS_APPLICABILITY, EvidenceGatedFusion, rank_anchored_fusion
from src.xai.fast import FastModel
from src.xai.methods import EXPENSIVE, INPUT_GRADIENT, METHODS, as_numpy, methods_for

DEVICE = torch.device("cuda:0")
DEFAULT_METHODS = ["gradcam_post", "gradcam_pre", "gradcampp", "hirescam", "layercam_stage3", "swin_tcam",
                   "integrated_gradients", "smoothgrad", "gradient_shap", "attnlrp", "center_gaussian"]  # attnlrp: Swin only
FUSION_BASES = ["swin_tcam", "gradcam_post"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["main", "sanity", "robustness", "shortcut"], default="main")
    p.add_argument("--sets", nargs="+", default=["test"])
    p.add_argument("--per-set", type=int, default=600)
    p.add_argument("--per-set-ext", type=int, help="cap for external cohorts (ext_*); default --per-set")
    p.add_argument("--baselines", nargs="+", default=["blur", "mean"], choices=["blur", "mean"],
                   help="replacement baselines of the patch-flipping test (E1 uses blur)")
    p.add_argument("--expensive-n", type=int, default=300, help="images per set for RISE/LIME/Score-CAM")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--expensive", nargs="*", default=sorted(EXPENSIVE))
    p.add_argument("--kappa-json", type=Path, help="EG-HAF v3 learned gate (from scripts.fit_gate)")
    p.add_argument("--artifact", default="ink")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=191)
    p.add_argument("--phase", default="phase6")
    p.add_argument("--no-faithfulness", action="store_true")
    p.add_argument("--no-compile", action="store_true", help="eager FastModel (debugging)")
    p.add_argument("--fast-chunk", type=int, default=32,
                   help="images per compiled call; 64 peaked at ~8.5 GiB in GradientSHAP and ran out of memory beside "
                        "the eager model on the 12 GB card (2026-12-27)")
    p.add_argument("--cpu-workers", type=int, default=2,
                   help="processes for CSM-v2, fusion and localization (each holds ~370 MB of private RAM; 6 left "
                        "only ~1.2 GB free on the 15 GB host beside desktop apps, 2026-12-28)")
    return p.parse_args(argv)


def load_run(run_dir: Path):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    state = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    manifest = load_manifest(ROOT / cfg["data"]["registry"])
    base = PROTOCOLS[cfg["data"]["protocol"]]
    spec = ProtocolSpec(base.name, base.dataset, base.label_space, cfg["data"].get("holdout_source"))
    data = build_protocol(manifest, spec)
    cfg["model"]["pretrained"] = False
    model = build_model(cfg["model"], len(spec.classes), len(CONCEPTS))
    model.load_state_dict(state["model"])
    model.to(DEVICE).eval()
    # Attribution needs gradients w.r.t. the input only. With weights frozen, backward skips weight gradients and the
    # activations kept for them: GradientSHAP's 32-image input-gradient stack ran out of GPU memory without this
    # (shortcut mode, 2026-12-26). Hook-based CAMs still see activation gradients, since the input requires grad.
    for prm in model.parameters():
        prm.requires_grad_(False)
    return cfg, model, data, spec


def select(rows: pd.DataFrame, idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """One image per group (first image id), then class-stratified up to n images."""
    sub = rows.iloc[idx].assign(pos=idx).sort_values("image_id").drop_duplicates("group_id")
    if len(sub) <= n:
        return sub.pos.to_numpy()
    rng = np.random.default_rng(seed)
    classes = sub.y.unique()
    per = max(1, n // len(classes))
    take = []
    for c in classes:
        g = sub[sub.y == c]
        take.append(g.iloc[rng.permutation(len(g))[:per]])
    chosen = pd.concat(take)
    rest = sub.drop(chosen.index)
    if len(chosen) < n:
        chosen = pd.concat([chosen, rest.iloc[rng.permutation(len(rest))[: n - len(chosen)]]])
    return np.sort(chosen.pos.to_numpy()[:n])


def done_keys(out_dir: Path, mode: str) -> set:
    keys = set()
    for shard in out_dir.glob(f"{mode}_shard_*.parquet"):
        df = pd.read_parquet(shard, columns=["set", "image_id"])
        keys |= set(zip(df.set, df.image_id))
    return keys


def write_shard(out_dir: Path, mode: str, records: list[dict], maps: dict[str, np.ndarray] | None = None) -> None:
    n = len(list(out_dir.glob(f"{mode}_shard_*.parquet")))
    pd.DataFrame(records).to_parquet(out_dir / f"{mode}_shard_{n:05d}.parquet", index=False)
    if maps:
        np.savez_compressed(out_dir / f"{mode}_maps_{n:05d}.npz", **maps)


def small(m: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(m)[None, None].float()
    return F.adaptive_avg_pool2d(t, 56)[0, 0].numpy().astype(np.float16)


def fused_maps(neural: dict[str, np.ndarray], rgb: np.ndarray, cls_name: str, csm, v2, v3) -> tuple[dict, dict]:
    res = csm.generate(rgb)
    prior, q = res.saliency, res.quality
    out, info = {"csm_prior": prior}, {"csm_quality": q}
    for base in FUSION_BASES:
        if base not in neural:
            continue
        g = v2.fuse(neural[base], prior, cls_name, q)
        out[f"egahf[{base}]"] = g.fused
        out[f"ra_egahf[{base}]"] = rank_anchored_fusion(neural[base], g.fused)
        fused, inf = v3(neural[base], prior, cls_name)
        out[f"egahf_v3[{base}]"] = fused
        info[f"v3_exact[{base}]"] = inf["exact"]
        info[f"v3_preserved_frac[{base}]"] = float(np.mean(list(preserved(neural[base], fused).values())))
    return out, info


_W: dict = {}


def _init_worker(kappa: dict) -> None:
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _W.update(csm=ClinicalSaliencyMaskV2(), v2=EvidenceGatedFusion(), v3=EvidenceGatedFusionV3(kappa))


def _cpu_job(per: dict, rgb: np.ndarray, cls_name: str, lesion: np.ndarray):
    """CPU half of one image: CSM-v2 prior, EG-HAF / RA-EG-HAF / EG-HAF v3 fusions, localization metrics."""
    neural = {k: per[k] for k in FUSION_BASES if k in per}
    fm, finfo = fused_maps(neural, rgb, cls_name, _W["csm"], _W["v2"], _W["v3"])
    allmaps = {**per, **fm}
    loc = {name: localization(m, lesion) for name, m in allmaps.items()}
    return fm, finfo, loc, {name: small(m) for name, m in allmaps.items()}


def main_mode(args, cfg, model, data, spec, loader, out_dir):
    rows, parts, classes = data.rows, data.parts, spec.classes
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    kappa = (yaml.safe_load(args.kappa_json.read_text())["kappa"] if args.kappa_json else
             {c: 0.5 * v for c, v in DEFAULT_CLASS_APPLICABILITY.items()})
    methods = methods_for(model, args.methods)
    # The selection is a deterministic function of the sets, caps and seed. It is rebuilt and saved whenever the
    # arguments change (2026-12-27: external cohorts capped at 300); images already scored stay in their shards.
    sel_path = out_dir / "selection_main.csv"
    frames = []
    for s in args.sets:
        if s not in parts:
            print(f"Set {s} not available for this protocol; skipping.")
            continue
        cap = args.per_set_ext if (s.startswith("ext_") and args.per_set_ext) else args.per_set
        pos = select(rows, parts[s], cap, args.seed)
        exp = set(select(rows, pos, args.expensive_n, args.seed + 1))
        frames.append(pd.DataFrame({"set": s, "pos": pos, "image_id": rows.image_id.to_numpy()[pos],
                                    "expensive": [p in exp for p in pos]}))
    selection = pd.concat(frames, ignore_index=True)
    if sel_path.exists():
        old = pd.read_csv(sel_path)
        if not old[["set", "image_id", "expensive"]].equals(selection[["set", "image_id", "expensive"]]):
            print(f"Selection changed ({len(old)} -> {len(selection)} images); the new one is saved.")
    selection.to_csv(sel_path, index=False)
    done = done_keys(out_dir, "main")
    todo = selection[[(s, i) not in done for s, i in zip(selection.set, selection.image_id)]]
    print(f"{len(todo)} of {len(selection)} images left")
    if todo.empty:
        return
    # Compiled fixed-shape copy for perturbation metrics and input-gradient methods; eager model for hooks.
    fast = FastModel(model, chunk=args.fast_chunk, compile=not args.no_compile)
    gen = torch.Generator(DEVICE).manual_seed(0)
    pool = ProcessPoolExecutor(args.cpu_workers, mp_context=mp.get_context("forkserver"),
                               initializer=_init_worker, initargs=(kappa,))

    def gpu_stage(set_name, chunk):
        """Neural maps for one batch on the GPU, then hand the CPU half of every image to the pool."""
        batch = next(loader.iterate(chunk.pos.to_numpy(), len(chunk)))
        x, mbits, _ = prepare(batch.images, batch.masks, False, aug, gen)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_all(x)
        target = out.logits.float().argmax(1)
        maps: dict[str, np.ndarray] = {}
        for m in methods:
            torch.cuda.empty_cache()  # return cached blocks between methods: RISE/LIME/Score-CAM fragment the pool
            maps[m] = as_numpy(METHODS[m](fast if m in INPUT_GRADIENT else model, x, target))
        exp_mask = chunk.expensive.to_numpy()
        if exp_mask.any():
            sel = torch.as_tensor(exp_mask, device=DEVICE)
            for m in args.expensive:
                torch.cuda.empty_cache()
                sub = as_numpy(METHODS[m](fast, x[sel], target[sel]))
                full = np.full((len(chunk),) + sub.shape[1:], np.nan, np.float32)
                full[exp_mask] = sub
                maps[m] = full
        rgb = (F.interpolate(batch.images.float(), size=x.shape[-2:], mode="bilinear", antialias=True)
               .round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
        lesion = ((mbits >> MASK_BIT_LESION) & 1).cpu().numpy()
        pers, futures = [], []
        for b in range(len(chunk)):
            per = {k: v[b] for k, v in maps.items() if not np.isnan(v[b]).any()}
            pers.append(per)
            futures.append(pool.submit(_cpu_job, per, rgb[b], classes[int(target[b])], lesion[b]))
        cmaps = (F.interpolate(out.concept_maps.float(), size=x.shape[-2:], mode="bilinear").cpu().numpy()
                 if out.concept_maps is not None else None)
        return dict(set_name=set_name, chunk=chunk, x=x, mbits=mbits.cpu().numpy(), target=target.cpu().numpy(),
                    pers=pers, futures=futures, cmaps=cmaps)

    def finish(ctx):
        """Collect the CPU half, run faithfulness/ROAD on the GPU over neural + fused maps, write a shard."""
        records, cache = [], {}
        for b, fut in enumerate(ctx["futures"]):
            fm, finfo, loc, smalls = fut.result()
            row = rows.iloc[ctx["chunk"].pos.iloc[b]]
            t = int(ctx["target"][b])
            per = {**ctx["pers"][b], **fm}
            base = {"set": ctx["set_name"], "image_id": row.image_id, "group_id": int(row.group_id), "y": int(row.y),
                    "pred": t, "pred_class": classes[t], "correct": t == int(row.y), **finfo}
            xb = ctx["x"][b:b + 1]
            faith = {} if args.no_faithfulness else faithfulness(fast, xb, per, t, baselines=tuple(args.baselines))
            roads = {} if args.no_faithfulness else road(fast, xb, per, t)
            for name in per:
                records.append({**base, "method": name, **loc[name], **faith.get(name, {}), **roads.get(name, {})})
                cache[f"{b}|{name}"] = smalls[name]
            if ctx["cmaps"] is not None and str(row.get("has_attr_masks")) == "True":
                for attribute, bit in ISIC18_ATTRIBUTES.items():
                    k = CONCEPT_INDEX[ISIC18_ATTR_TO_CONCEPT[attribute]]
                    am = (ctx["mbits"][b] >> bit) & 1
                    if am.sum():
                        records.append({**base, "method": f"scope_concept[{CONCEPTS[k]}]",
                                        "concept_am_iou": concept_iou(ctx["cmaps"][b, k], am)})
        write_shard(out_dir, "main", records, {"keys": np.array(list(cache)), **{str(i): v for i, v in enumerate(cache.values())}})

    try:
        pending = None
        for set_name, chunk_df in todo.groupby("set", sort=False):
            for start in range(0, len(chunk_df), args.batch):
                ctx = gpu_stage(set_name, chunk_df.iloc[start:start + args.batch])
                if pending is not None:  # its CPU half ran while this batch was on the GPU
                    finish(pending)
                pending = ctx
                print(f"{set_name}: {min(start + args.batch, len(chunk_df))}/{len(chunk_df)}"
                      + (f" | GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, peak "
                         f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if os.environ.get("XAI_MEM_DEBUG") else ""),
                      flush=True)
        if pending is not None:
            finish(pending)
    finally:
        pool.shutdown(cancel_futures=True)


def cascading_modules(model) -> list[tuple[str, list[tuple[str, torch.nn.Parameter]]]]:
    """Top-down parameter groups randomised cumulatively: head first, then backbone stages."""
    head = [(n, p) for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [("head", head)]
    bb = model.backbone
    stages = list(bb.features) if hasattr(bb, "features") else list(bb.net.blocks)
    for i in reversed(range(len(stages))):
        groups.append((f"backbone.stage{i}", list(stages[i].named_parameters())))
    return groups


def sanity_mode(args, cfg, model, data, spec, loader, out_dir):
    rows, parts = data.rows, data.parts
    pos = select(rows, parts["test"], min(args.per_set, 200), args.seed)
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    methods = methods_for(model, args.methods)
    methods = [m for m in methods if m != "center_gaussian"]
    gen = torch.Generator(DEVICE).manual_seed(0)
    reference: dict[str, np.ndarray] = {}
    xs, targets = [], []
    for start in range(0, len(pos), args.batch):
        batch = next(loader.iterate(pos[start:start + args.batch], len(pos[start:start + args.batch])))
        x, _, _ = prepare(batch.images, batch.masks, False, aug, gen)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xs.append(x)
            targets.append(model.forward_all(x).logits.float().argmax(1))
    for m in methods:
        reference[m] = np.concatenate([as_numpy(METHODS[m](model, x, t)) for x, t in zip(xs, targets)])
    randomised = copy.deepcopy(model)
    records = []
    torch.manual_seed(args.seed)
    for level, (name, params) in enumerate(cascading_modules(randomised)):
        with torch.no_grad():
            for pname, p in params:  # norm gains -> 1 + noise, biases -> noise, weights -> N(0, 0.02)
                mean = 1.0 if p.ndim == 1 and pname.endswith("weight") else 0.0
                torch.nn.init.normal_(p, mean=mean, std=0.02)
        for m in methods:
            maps = np.concatenate([as_numpy(METHODS[m](randomised, x, t)) for x, t in zip(xs, targets)])
            for i in range(len(maps)):
                rho = spearmanr(reference[m][i].ravel(), maps[i].ravel()).statistic
                records.append({"level": level, "randomised_through": name, "method": m,
                                "image_id": rows.image_id.iloc[pos[i]], "spearman": float(rho)})
        print(f"randomised through {name}")
    pd.DataFrame(records).to_parquet(out_dir / "sanity_cascading.parquet", index=False)


def robustness_mode(args, cfg, model, data, spec, loader, out_dir):
    rows, parts = data.rows, data.parts
    pos = select(rows, parts["test"], min(args.per_set, 200), args.seed)
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    gen = torch.Generator(DEVICE).manual_seed(0)
    methods = methods_for(model, [m for m in args.methods if m != "center_gaussian"])
    records = []
    for start in range(0, len(pos), args.batch):
        idx = pos[start:start + args.batch]
        batch = next(loader.iterate(idx, len(idx)))
        x, _, _ = prepare(batch.images, batch.masks, False, aug, gen)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = model.forward_all(x).logits.float().argmax(1)
        for m in methods:
            sens = max_sensitivity(lambda xx, tt, m=m: METHODS[m](model, xx, tt), x, t)
            for i, v in enumerate(sens):
                records.append({"method": m, "image_id": rows.image_id.iloc[idx[i]], "max_sensitivity": float(v)})
    pd.DataFrame(records).to_parquet(out_dir / "robustness.parquet", index=False)


def shortcut_mode(args, cfg, model, data, spec, loader, out_dir):
    """Insert the artifact on clean test images of every class except the shortcut class."""
    rows, parts, classes = data.rows, data.parts, spec.classes
    sc = cfg.get("shortcut") or {"class": "mel"}
    target_c = classes.index(sc["class"])
    test = parts["test"][rows.y.to_numpy()[parts["test"]] != target_c]
    pos = select(rows, test, min(args.per_set, 300), args.seed)
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    methods = methods_for(model, args.methods)
    methods = [m for m in methods if m != "center_gaussian"]
    records = []
    for start in range(0, len(pos), args.batch):
        idx = pos[start:start + args.batch]
        batch = next(loader.iterate(idx, len(idx)))
        gen = torch.Generator(DEVICE).manual_seed(args.seed + start)
        x, _, _ = prepare(batch.images, batch.masks, False, aug, gen)
        gen = torch.Generator(DEVICE).manual_seed(args.seed + start)
        xa, _, art = prepare(batch.images, batch.masks, False, aug, gen, artifact_kinds=[args.artifact] * len(idx))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            p_clean = model.forward_all(x).logits.float().softmax(1)
            p_art = model.forward_all(xa).logits.float().softmax(1)
        t = p_art.argmax(1)
        for m in methods:
            maps = METHODS[m](model, xa, t)
            energy = (maps * art).flatten(1).sum(1) / maps.flatten(1).sum(1).clamp_min(1e-12)
            for i in range(len(idx)):
                records.append({"method": m, "image_id": rows.image_id.iloc[idx[i]],
                                "p_shortcut_clean": float(p_clean[i, target_c]), "p_shortcut_art": float(p_art[i, target_c]),
                                "flipped": bool(t[i] == target_c and p_clean[i].argmax() != target_c),
                                "artifact_area": float(art[i].float().mean()), "energy_on_artifact": float(energy[i])})
    df = pd.DataFrame(records)
    df.to_parquet(out_dir / f"shortcut_{args.artifact}.parquet", index=False)
    write_json(out_dir / f"shortcut_{args.artifact}_summary.json",
               {"flip_rate": float(df.drop_duplicates("image_id").flipped.mean()),
                "energy_on_artifact": df.groupby("method").energy_on_artifact.mean().to_dict()})


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg, model, data, spec = load_run(args.run_dir)
    ctarget, cweight = concept_targets(data.rows)
    images, masks = open_cache(ROOT / cfg["data"]["cache"])
    loader = MemmapLoader(images, masks, data.rows.cache_idx.to_numpy(), data.rows.y.to_numpy(), ctarget, cweight, DEVICE)
    out_dir = args.run_dir / "xai"
    out_dir.mkdir(exist_ok=True)
    clock, status = Stopwatch(), "interrupted"
    try:
        {"main": main_mode, "sanity": sanity_mode, "robustness": robustness_mode, "shortcut": shortcut_mode}[args.mode](
            args, cfg, model, data, spec, loader, out_dir)
        status = "done"
    finally:
        ledger_append(f"{args.run_dir.name}:xai-{args.mode}", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
