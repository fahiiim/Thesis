"""Audit rank-anchored clinical fusion and render comparable attribution overlays."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.evaluation.rigor import area_matched_iou, patch_flipping, saliency_auprc
from src.models.swin_classifier import EnhancedSwinTransformer
from src.utils.data_v2 import CLASSES, align_mask, load_rgb, preprocess, stratified, to_tensor
from src.xai.csm_v2 import ClinicalSaliencyMaskV2
from src.xai.gated_fusion import EvidenceGatedFusion, patch_order, rank_anchored_fusion
from src.xai.token_cam import SwinTokenCAM


ANCHOR_PATCH = 16
ANCHOR_FRACTIONS = (0.10, 0.25, 0.50)
PROBE_PATCH = 28
PROBE_STEPS = 8
METHODS = ("Center Gaussian", "CSM-v2", "Post-LN Grad-CAM", "Swin-TCAM", "EG-HAF", "Rank-anchored EG-HAF")
PLOT_NAMES = ("Center Gaussian", "Clinical prior", "Post-LN Grad-CAM", "Swin-TCAM", "EG-HAF", "Rank-anchored EG-HAF")


def read_image_and_mask(image_path, mask_path):
    rgb = load_rgb(image_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    mask = align_mask(rgb, (mask > 127).astype(np.uint8))
    if not 0 < mask.sum() < mask.size:
        raise ValueError(f"Reference mask has empty foreground or background: {mask_path}")
    return preprocess(rgb, mode="legacy"), mask


def bootstrap_summary(cases, draws=2000):
    rng = np.random.default_rng(42)
    n = cases.image_id.nunique()
    indices = rng.integers(n, size=(draws, n))
    metrics = ["am_iou", "auprc", "srg_blur", "srg_mean"]
    panels = {metric: cases.pivot(index="image_id", columns="method", values=metric) for metric in metrics}
    summary = []
    for method in METHODS:
        for metric, panel in panels.items():
            value = panel[method].to_numpy()
            difference = value - panel["Swin-TCAM"].to_numpy()
            lo, hi = np.quantile(value[indices].mean(1), [0.025, 0.975])
            diff_lo, diff_hi = np.quantile(difference[indices].mean(1), [0.025, 0.975])
            summary.append({
                "method": method, "metric": metric, "mean": value.mean(), "ci_low": lo, "ci_high": hi,
                "delta_vs_swin_tcam": difference.mean(), "delta_ci_low": diff_lo, "delta_ci_high": diff_hi,
            })
    return pd.DataFrame(summary)


def render_gallery(images, output):
    display = ("CSM-v2", "Post-LN Grad-CAM", "Swin-TCAM", "EG-HAF", "Rank-anchored EG-HAF")
    fig, axes = plt.subplots(len(images), len(display) + 1, figsize=(13.4, 2.13 * len(images) + 0.85), squeeze=False)
    fig.subplots_adjust(left=0.045, right=0.983, bottom=0.09, top=0.92, wspace=0.10, hspace=0.28)
    cmap = plt.get_cmap("inferno")
    for row, case in enumerate(images):
        rgb, mask, maps = case["rgb"], case["mask"], case["maps"]
        for col, method in enumerate((None, *display)):
            ax = axes[row, col]
            ax.imshow(rgb)
            if method is not None:
                values = np.clip(maps[method], 0, 1)
                ax.imshow(values, cmap=cmap, vmin=0, vmax=1, alpha=np.asarray(0.80 * values**0.45))
                ax.text(0.5, -0.07, f"IoU {area_matched_iou(values, mask)*100:.1f}%",
                        ha="center", va="top", transform=ax.transAxes, fontsize=9, color="#27354b")
            else:
                text = f"{case['image_id']}  ·  {case['dx'].upper()} → {case['pred'].upper()}"
                ax.text(0.5, -0.07, text, ha="center", va="top", transform=ax.transAxes, fontsize=8.3,
                        color=("#9c3f35" if case["dx"] != case["pred"] else "#27354b"))
            ax.contour(mask, levels=[0.5], colors=["#6ff4f0"], linewidths=0.85)
            ax.set_axis_off()
            if row == 0:
                title = {"CSM-v2": "Clinical prior", "Rank-anchored EG-HAF": "Rank-anchored\nEG-HAF"}.get(method, method)
                ax.set_title(title or "Image and reference", fontsize=10.5, fontweight="bold", color="#172136")
    cax = fig.add_axes([0.64, 0.029, 0.205, 0.010])
    legend = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), cax=cax,
                          orientation="horizontal", ticks=(0, 0.5, 1))
    legend.ax.tick_params(labelsize=8, length=2)
    fig.text(0.845, 0.035, "  Relative saliency", fontsize=8.5, va="center", color="#27354b")
    fig.text(0.05, 0.035, "Cyan outline shows the lesion reference. Labels show reference → model prediction.",
             fontsize=8.5, va="center", color="#27354b")
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def render_summary(summary, n, output):
    colors = ("#8794a5", "#8794a5", "#526f89", "#526f89", "#bc743c", "#11766d")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.0))
    y = np.arange(len(METHODS))
    for ax, metric, label, scale in (
        (axes[0], "am_iou", "Area-matched IoU (%)", 100),
        (axes[1], "srg_blur", "Off-grid blur SRG (nats)", 1),
    ):
        data = summary[summary.metric == metric].set_index("method").loc[list(METHODS)]
        for j, (m, lo, hi) in enumerate(data[["mean", "ci_low", "ci_high"]].to_numpy()):
            ax.errorbar(m*scale, j, xerr=[[max(0, m-lo)*scale], [max(0, hi-m)*scale]],
                        fmt="o", markersize=5.5, color=colors[j], lw=1.65, capsize=3)
        ax.set_yticks(y, labels=PLOT_NAMES, fontsize=9)
        ax.set_ylim(len(METHODS) - 0.45, -0.55)
        ax.set_xlabel(label, fontsize=10)
        ax.grid(axis="x", color="#dce3e9", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.205, right=0.98, wspace=0.70)
    fig.text(0.205, 0.922, f"Attribution benchmark  ·  {n} lesion groups", fontsize=14,
             fontweight="bold", color="#172136")
    fig.text(0.205, 0.045, "Points show means. Intervals show 95% bootstrap uncertainty. SRG uses 28-pixel patches.",
             fontsize=8.4, color="#27354b")
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--masks", type=Path, default=Path("data/ham10000_masks/HAM10000_segmentations_lesion_tschandl"))
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive.")
    manifest_path = args.run_dir / "split_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    if (manifest.groupby("group_id").split.nunique() != 1).any():
        raise ValueError("A lesion group spans multiple splits.")
    pool = manifest[manifest.split == args.split].sort_values("image_id").drop_duplicates("group_id")
    cases = stratified(pool, per_class=args.per_class, seed=191).sort_values("image_id")
    checkpoint = args.run_dir / "best.pth"
    image_dir = Path(json.loads((args.run_dir / "run_config.json").read_text())["images"])
    output = args.run_dir / f"xai_rank_anchored_{args.split}"
    output.mkdir(exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv2.setNumThreads(1)
    model = EnhancedSwinTransformer(checkpoint_path=str(checkpoint)).to(device).eval()
    explainer = SwinTokenCAM(model)
    clinical = ClinicalSaliencyMaskV2()
    fusion = EvidenceGatedFusion()
    p = np.arange(224) - 111.5
    center = np.exp(-(p[:, None]**2 + p[None, :]**2)/(2 * 56**2))
    readings, audits, gallery = [], [], {}

    for index, case in enumerate(cases.itertuples(index=False), start=1):
        rgb, mask = read_image_and_mask(image_dir / case.filename, args.masks / f"{case.image_id}_segmentation.png")
        x = to_tensor(rgb).unsqueeze(0).to(device)
        cam = explainer(x)
        pred_idx = int(cam.target[0].item())
        pred = CLASSES[pred_idx]
        neural = cam.fused[0].cpu().numpy()
        prior = clinical.generate(rgb)
        gate = fusion.fuse(neural, prior.saliency, class_name=pred, quality=prior.quality)
        maps = dict(zip(METHODS, (center, prior.saliency, cam.stage4[0].cpu().numpy(), neural, gate.fused,
                                  rank_anchored_fusion(neural, gate.fused, ANCHOR_PATCH, ANCHOR_FRACTIONS))))

        ordered = {m: patch_order(maps[m], ANCHOR_PATCH) for m in METHODS[-3:]}
        for fraction in ANCHOR_FRACTIONS:
            count = round(fraction * len(ordered["Swin-TCAM"]))
            for direction in ("highest", "lowest"):
                select = slice(count) if direction == "highest" else slice(-count, None)
                reference = set(ordered["Swin-TCAM"][select])
                for method in METHODS[-2:]:
                    actual = set(ordered[method][select])
                    audits.append({"image_id": case.image_id, "method": method, "fraction": fraction,
                                   "direction": direction, "set_equal": reference == actual,
                                   "patch_jaccard": len(reference & actual) / len(reference | actual)})

        blur = patch_flipping(model, x, maps, pred_idx, patch=PROBE_PATCH, steps=PROBE_STEPS, baseline="blur")
        mean = patch_flipping(model, x, maps, pred_idx, patch=PROBE_PATCH, steps=PROBE_STEPS, baseline="mean")
        for method, attribution in maps.items():
            readings.append({"image_id": case.image_id, "group_id": case.group_id, "dx": case.dx,
                             "target": pred, "method": method, "effective_kappa": gate.kappa,
                             "am_iou": area_matched_iou(attribution, mask), "auprc": saliency_auprc(attribution, mask),
                             "srg_blur": blur[method]["srg"], "srg_mean": mean[method]["srg"]})
        category = ("mel_correct" if pred == "mel" else "mel_missed") if case.dx == "mel" else case.dx
        if category in ("mel_correct", "mel_missed", "df", "nv") and category not in gallery:
            gallery[category] = {"rgb": rgb, "mask": mask, "maps": maps,
                                 "image_id": case.image_id, "dx": case.dx, "pred": pred}
        if index % 10 == 0 or index == len(cases):
            print(f"XAI maps and probes evaluated on {index}/{len(cases)} images.", flush=True)

    frame = pd.DataFrame(readings)
    frame.to_csv(output / "per_image.csv", index=False)
    anchor_audit = pd.DataFrame(audits)
    anchor_audit.to_csv(output / "anchor_checks.csv", index=False)
    if not anchor_audit[anchor_audit.method == METHODS[-1]].set_equal.all():
        raise RuntimeError("Rank-anchored projection changed a protected patch set.")
    summary = bootstrap_summary(frame)
    summary.to_csv(output / "summary.csv", index=False)
    gallery_cases = [gallery[key] for key in ("mel_correct", "mel_missed", "df", "nv") if key in gallery]
    with checkpoint.open("rb") as source:
        checkpoint_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    (output / "config.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha256, "split": args.split,
        "sample_seed": 191, "max_per_class": args.per_class, "groups": len(cases),
        "anchor_patch": ANCHOR_PATCH, "anchor_fractions": ANCHOR_FRACTIONS,
        "evaluation_patch": PROBE_PATCH, "evaluation_steps": PROBE_STEPS,
        "gallery_image_ids": [case["image_id"] for case in gallery_cases],
    }, indent=2) + "\n", encoding="utf-8")
    render_gallery(gallery_cases, output / "xai_gallery.png")
    render_summary(summary, len(cases), output / "xai_ablation.png")
    print(summary.to_string(index=False), flush=True)
    print(anchor_audit.groupby("method").set_equal.agg(["sum", "count"]), flush=True)


if __name__ == "__main__":
    main()
