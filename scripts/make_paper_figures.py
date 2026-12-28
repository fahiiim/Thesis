"""Paper figures (CPU only) from paper/tables/numbers.json, the XAI parquet shards and the cached maps.

    python -m scripts.make_paper_figures            # all figures -> paper/figures/fig_*.pdf
    python -m scripts.make_paper_figures --only e4  # one figure

Style: one categorical order everywhere (black box, SCOPE-v1, SCOPE-v2 = slots 1-3 of the validated palette),
thin marks, a recessive grid, text in ink colours only, no dual axes. Fonts are embedded as TrueType (pdf.fonttype 42).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import xai_tables as X  # noqa: E402

OUT = ROOT / "paper" / "figures"
NUM = ROOT / "paper" / "tables" / "numbers.json"
INK, MUTED, AXIS, GRID, FAINT = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#b5b5b5"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = {"bb": C[0], "scope": C[1], "scope-v2": C[2]}
MODEL_NAME = {"bb": "Black box", "scope": "SCOPE-v1", "scope-v2": "SCOPE-v2"}
FULL = 6.3  # text width of the manuscript, inches
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cfe2f8", "#257de0", "#0d3b73"])

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"], "font.size": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.labelsize": 7.5, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": MUTED, "ytick.labelcolor": INK, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.6, "ytick.major.width": 0, "ytick.major.size": 0, "legend.frameon": False,
    "legend.fontsize": 7, "legend.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.dpi": 150,
})


def numbers() -> dict:
    return json.loads(NUM.read_text())


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", f"paper/figures/{name}.pdf")


def ygrid_off(ax):
    ax.grid(axis="y", visible=False)


def place_labels(ax, items, fontsize=6.3, pad=1.5):
    """Greedy label placement: each (x, y, text, colour) label takes the nearest candidate offset whose box overlaps
    neither an earlier label nor any plotted point; labels set away from their point get a thin leader line."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform([(x, y) for x, y, _, _ in items])
    r_px = 3.2 * fig.dpi / 72
    placed = []
    cands = []
    for r in (5, 10, 16, 23, 31):
        for ang in (0, 180, 25, -25, 155, 205, 60, -60, 120, -120, 90, -90):
            dx, dy = r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))
            cands.append((dx, dy, "left" if dx > 2 else ("right" if dx < -2 else "center"), r))
    for x, y, text, col in items:
        best = None
        for dx, dy, ha, r in cands:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color=col,
                            ha=ha, va="center")
            bb = t.get_window_extent(renderer)
            bb = bb.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            hit_label = any(bb.overlaps(o) for o in placed)
            hit_point = any(bb.x0 - r_px < qx < bb.x1 + r_px and bb.y0 - r_px < qy < bb.y1 + r_px for qx, qy in pts)
            inside = ax.bbox.contains(bb.x0, bb.y0) and ax.bbox.contains(bb.x1, bb.y1)
            t.remove()
            if not hit_label and not hit_point and inside:
                best = (dx, dy, ha, r, bb)
                break
        dx, dy, ha, r, bb = best if best else (5, 0, "left", 5, None)
        leader = dict(arrowstyle="-", color=FAINT, lw=0.5, shrinkA=0, shrinkB=3.5) if r > 7 else None
        t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color=col,
                        ha=ha, va="center", arrowprops=leader)
        placed.append(bb if bb is not None else t.get_window_extent(renderer))


def legend_handles(items, marker="o", filled=True):
    return [Line2D([], [], marker=marker, linestyle="none", markersize=5, markeredgewidth=1, color=c,
                   markerfacecolor=c if filled else "white", label=l) for l, c in items]


# --------------------------------------------------------------------------------------------------------------------
def fig_accuracy(n: dict) -> None:
    """(a) Balanced accuracy per model and protocol (seeds and mean ± SD); (b) E3 forest plot."""
    models = [("bb-swin", "Black box (Swin V2-B)"), ("scope-swin", "SCOPE-v1 (Swin V2-B)"),
              ("scope-swin-v2", "SCOPE-v2 (Swin V2-B)"), ("cbm-swin", "Joint CBM (Swin V2-B)"),
              ("cbm-swin-v2", "Joint CBM-v2 (Swin V2-B)"), ("posthoc-cbm-swin", "Post-hoc CBM (Swin V2-B)"),
              ("bb-convnext", "Black box (ConvNeXt-B)"), ("scope-convnext", "SCOPE-v1 (ConvNeXt-B)"),
              ("bcos-vit", "B-cos ViT-B"), ("pipnet-convnext", "PIP-Net (ConvNeXt-T)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.9), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.85})
    prot = [("ham", "HAM10000", C[0], -0.17), ("isic19", "ISIC 2019", C[1], 0.17)]
    for i, (fam, lab) in enumerate(models):
        for p, plab, col, off in prot:
            rec = n["classification"].get(p, {}).get(fam)
            if not rec:
                continue
            vals = np.array([v["bal_acc"] for v in rec["per_seed"].values()]) * 100
            a.scatter(vals, np.full(len(vals), i + off), s=7, color=col, alpha=0.35, linewidths=0, zorder=2)
            m = vals.mean()
            if len(vals) > 1:
                sd = vals.std(ddof=1)
                a.plot([m - sd, m + sd], [i + off] * 2, color=col, lw=1.1, zorder=3)
            a.scatter([m], [i + off], s=22, color=col, edgecolors="white", linewidths=0.6, zorder=4)
    a.set_yticks(range(len(models)), [m[1] for m in models])
    a.invert_yaxis()
    a.set_xlabel("Balanced accuracy, internal test (%)")
    a.set_title("a  Classification", pad=16)
    a.legend(handles=legend_handles([(p[1], p[2]) for p in prot]), loc="lower left", ncol=2,
             bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    ygrid_off(a)

    rows = [("e3", "ham/swin/pooled", "SCOPE-v1, Swin, HAM10000"), ("e3", "ham/convnext/s1", "SCOPE-v1, ConvNeXt, HAM10000"),
            ("e3_v2", "ham/swin/pooled", "SCOPE-v2, Swin, HAM10000"), ("e3", "isic19/swin/pooled", "SCOPE-v1, Swin, ISIC 2019"),
            ("e3", "isic19/convnext/s1", "SCOPE-v1, ConvNeXt, ISIC 2019"), ("e3_v2", "isic19/swin/pooled", "SCOPE-v2, Swin, ISIC 2019")]
    for i, (fam, key, lab) in enumerate(rows):
        for rule, off, filled in (("", -0.14, True), ("_raw", 0.14, False)):
            r = n.get(fam + rule, {}).get("results", {}).get(key)
            if r is None:
                continue
            col = INK if filled else MUTED
            b.plot([100 * r["lo"], 100 * r["hi"]], [i + off] * 2, color=col, lw=1.0, zorder=3)
            b.scatter([100 * r["diff"]], [i + off], s=20, color=col if filled else "white", edgecolors=col, linewidths=1,
                      zorder=4)
    b.axvline(0, color=AXIS, lw=0.8, zorder=1)
    b.axvline(-1.5, color=C[7], lw=0.8, ls=(0, (3, 2)), zorder=1)
    b.text(-1.8, 4.5, "margin", color=MUTED, fontsize=6.5, ha="right", va="center")
    b.set_yticks(range(len(rows)), [r[2] for r in rows])
    b.set_ylim(len(rows) - 0.5, -0.5)
    b.set_xlabel("SCOPE minus black box, balanced accuracy (points)")
    b.set_title("b  E3 non-inferiority (95% CI)", pad=16)
    b.legend(handles=[Line2D([], [], marker="o", ls="-", lw=1, color=INK, markersize=4.5, label="balanced BCTS (primary)"),
                      Line2D([], [], marker="o", ls="-", lw=1, color=MUTED, markerfacecolor="white", markersize=4.5,
                             label="raw argmax")],
             loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    ygrid_off(b)
    save(fig, "fig_accuracy")


def fig_external(n: dict) -> None:
    cohorts = [("ext_bcn20000", "BCN20000"), ("ext_isic2019_msk", "MSK"), ("ext_isic2020", "ISIC 2020"),
               ("ext_ph2", "PH2"), ("ext_derm7pt", "Derm7pt"), ("ext_ddi", "DDI")]
    fams = [("bb-swin", "bb"), ("scope-swin", "scope"), ("scope-swin-v2", "scope-v2")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, metric, xlabel in ((axes[0], "bal_acc", "Balanced accuracy (%)"), (axes[1], "macro_auroc", "Macro AUROC")):
        for i, (coh, _) in enumerate(cohorts):
            for j, (fam, key) in enumerate(fams):
                rec = n["external"]["ham"].get(coh, {}).get(fam)
                if not rec:
                    continue
                vals = np.array([v[metric] for v in rec["per_seed"].values()]) * (100 if metric == "bal_acc" else 1)
                y = i + (j - 1) * 0.22
                col = MODEL_COLOR[key]
                ax.scatter(vals, np.full(len(vals), y), s=6, color=col, alpha=0.35, linewidths=0, zorder=2)
                if len(vals) > 1:
                    sd = vals.std(ddof=1)
                    ax.plot([vals.mean() - sd, vals.mean() + sd], [y, y], color=col, lw=1.0, zorder=3)
                ax.scatter([vals.mean()], [y], s=20, color=col, edgecolors="white", linewidths=0.5, zorder=4)
        ax.set_xlabel(xlabel)
        ygrid_off(ax)
    axes[0].set_yticks(range(len(cohorts)), [c[1] for c in cohorts])
    axes[0].invert_yaxis()
    axes[0].legend(handles=legend_handles([(MODEL_NAME[k], MODEL_COLOR[k]) for _, k in fams]), ncol=3,
                   loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
    save(fig, "fig_external")


def _parse_ms(s: str) -> tuple[float, float]:
    s = str(s)
    if "±" in s:
        m, sd = s.split("±")
        return float(m), float(sd)
    return float(s), float("nan")


def fig_concepts(n: dict) -> None:
    t1 = pd.read_csv(ROOT / "paper/tables/e2_concepts.csv")
    t2 = pd.read_csv(ROOT / "paper/tables/e2_concepts_v2.csv")
    cohorts = [("ext_derm7pt", "Derm7pt test"), ("ext_ph2", "PH2"), ("ext_ddi", "DDI (SkinCon colours)")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.9), sharey=True, gridspec_kw={"wspace": 0.1})
    order = ["SCOPE-v2", "SCOPE-v1", "Joint CBM-v2", "Joint CBM", "Post-hoc CBM"]
    colors = {"SCOPE-v2": MODEL_COLOR["scope-v2"], "SCOPE-v1": MODEL_COLOR["scope"]}
    for ax, (coh, title) in zip(axes, cohorts):
        r1, r2 = t1[(t1.protocol == "ham") & (t1.cohort == coh)], t2[(t2.protocol == "ham") & (t2.cohort == coh)]
        vals = {}
        if len(r1):
            vals["SCOPE-v1"] = _parse_ms(r1.iloc[0].scope)
            for _, r in r1.iterrows():
                vals[{"joint CBM": "Joint CBM", "post-hoc CBM": "Post-hoc CBM"}[r.versus]] = _parse_ms(r.comparator)
        if len(r2):
            vals["SCOPE-v2"] = _parse_ms(r2.iloc[0].scope)
            for _, r in r2.iterrows():
                if r.versus == "joint CBM-v2":
                    vals["Joint CBM-v2"] = _parse_ms(r.comparator)
        for i, name in enumerate(order):
            if name not in vals:
                continue
            m, sd = vals[name]
            col = colors.get(name, MUTED)
            if not np.isnan(sd):
                ax.plot([m - sd, m + sd], [i, i], color=col, lw=1.0)
            ax.scatter([m], [i], s=22, color=col, edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(0.5, color=AXIS, lw=0.8, zorder=1)
        ax.set_title(title, fontweight="normal", fontsize=7.5)
        ax.set_xlabel("Mean concept AUROC")
        ygrid_off(ax)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    save(fig, "fig_concepts")


def fig_xai_map(n: dict) -> None:
    """Faithfulness (SRG) against localisation (AM-IoU) on the shared HAM10000 expensive subset, two models."""
    inputs = {}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.5), gridspec_kw={"wspace": 0.22})
    for ax, key, title in ((axes[0], "bb-swin", "a  Black box (Swin V2-B)"), (axes[1], "scope-swin", "b  SCOPE-v1 (Swin V2-B)")):
        df = X.load(key, inputs, str, lambda p: "")
        s = df[(df["set"] == "test") & df.expensive & ~df.method.str.startswith("scope_concept[")]
        g = s.groupby("method")[["am_iou", "srg_blur_p16"]].mean()
        g = g.drop([m for m in ("ra_egahf[swin_tcam]", "ra_egahf[gradcam_post]", "egahf[swin_tcam]",
                                "egahf[gradcam_post]", "hirescam") if m in g.index])  # HiResCAM = Grad-CAM here
        srg = g.srg_blur_p16.sort_values(ascending=False)
        outliers = list(srg.index[:1]) if srg.iloc[0] - srg.iloc[1] > 1.0 else []  # LIME: far above the rest
        top = srg.drop(outliers).max() + 0.35
        for m in outliers:  # drawn at the upper edge with its value, so the rest keep a readable scale
            ax.scatter(g.loc[m].am_iou, top, marker="^", s=22, color=MUTED, zorder=3, clip_on=False)
            ax.annotate(f"LIME (SRG {g.loc[m].srg_blur_p16:.2f}, off scale)", (g.loc[m].am_iou, top), xytext=(6, 0),
                        textcoords="offset points", fontsize=6.3, color=MUTED, va="center")
        g = g.drop(outliers)
        ax.set_ylim(g.srg_blur_p16.min() - 0.2, top + 0.08)
        for m, r in g.iterrows():
            ctrl = m in X.CONTROLS
            intr = m in X.INTRINSIC
            fused = m.startswith("egahf_v3")
            col = MODEL_COLOR["scope"] if intr else (C[0] if fused else MUTED)
            ax.scatter(r.am_iou, r.srg_blur_p16, s=24 if (intr or fused) else 14, zorder=3,
                       color="white" if ctrl else col, edgecolors=col, linewidths=0.9)
        for base in ("swin_tcam", "gradcam_post"):
            f = f"egahf_v3[{base}]"
            if f in g.index:
                ax.annotate("", xy=(g.loc[f].am_iou, g.loc[f].srg_blur_p16), xytext=(g.loc[base].am_iou, g.loc[base].srg_blur_p16),
                            arrowprops=dict(arrowstyle="-|>", color=C[0], lw=0.9, shrinkA=3, shrinkB=3, mutation_scale=7),
                            zorder=2)
        short = {"lime_grid": "LIME", "rise": "RISE", "scorecam": "Score-CAM", "attnlrp": "AttnLRP", "smoothgrad": "SmoothGrad",
                 "integrated_gradients": "IG", "gradient_shap": "GradientSHAP", "gradcam_post": "Grad-CAM",
                 "gradcam_pre": "Grad-CAM (pre-LN)", "swin_tcam": "Swin-TCAM", "layercam_stage3": "LayerCAM",
                 "center_gaussian": "centre Gaussian", "csm_prior": "lesion prior", "scope": "SCOPE map",
                 "egahf_v3[swin_tcam]": "EG-HAF v3 (TCAM)", "egahf_v3[gradcam_post]": "EG-HAF v3 (Grad-CAM)",
                 "gradcampp": "Grad-CAM++"}
        prio = ["scope", "egahf_v3[gradcam_post]", "egahf_v3[swin_tcam]", "gradcam_post", "swin_tcam"]
        order = [m for m in prio if m in g.index] + [m for m in g.index if m not in prio and m in short]
        place_labels(ax, [(g.loc[m].am_iou, g.loc[m].srg_blur_p16, short[m],
                           INK if (m in X.INTRINSIC or m.startswith("egahf_v3")) else MUTED) for m in order])
        ax.set_xlabel("AM-IoU with the lesion mask (localisation)")
        ax.set_title(title)
    axes[0].set_ylabel("SRG, blur, 16 px (faithfulness)")
    save(fig, "fig_xai_map")


def fig_e1(n: dict) -> None:
    sets = [("test", "HAM10000 test"), ("ext_ph2", "PH2"), ("ext_derm7pt", "Derm7pt"), ("ext_isic2019_msk", "MSK"),
            ("ext_bcn20000", "BCN20000"), ("ext_ddi", "DDI")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True, gridspec_kw={"wspace": 0.1})
    series = [("e1", "ham/swin/{set}/{metric}/{comp}", "scope"), ("e1_v2", "SCOPE-v2 (Swin V2-B)/{set}/{metric}/{comp}", "scope-v2")]
    e1 = n["e1"]["results"] if "results" in n["e1"] else n["e1"]
    for ax, metric, lab in ((axes[0], "srg_blur_p16", "SRG (blur, 16 px)"), (axes[1], "road_gap", "ROAD gap")):
        for i, (st, _) in enumerate(sets):
            k = 0
            for fam, tmpl, key in series:
                for comp, filled in (("same SCOPE model", True), ("black-box twin", False)):
                    res = e1 if fam == "e1" else n["e1_v2"]
                    r = _find_e1(res, fam, st, metric, comp)
                    y = i - 0.27 + k * 0.18
                    k += 1
                    if r is None:
                        continue
                    col = MODEL_COLOR[key]
                    ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=0.9)
                    ax.scatter([r["diff"]], [y], s=14, color=col if filled else "white", edgecolors=col, linewidths=0.9,
                               zorder=3)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        ax.set_xlabel(f"Difference in {lab}")
        ygrid_off(ax)
    axes[0].set_yticks(range(len(sets)), [s[1] for s in sets])
    axes[0].invert_yaxis()
    h = legend_handles([("SCOPE-v1", MODEL_COLOR["scope"]), ("SCOPE-v2", MODEL_COLOR["scope-v2"])])
    h += [Line2D([], [], marker="o", ls="none", color=INK, markersize=4.5, label="vs same model"),
          Line2D([], [], marker="o", ls="none", color=INK, markerfacecolor="white", markersize=4.5, label="vs black-box twin")]
    axes[0].legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.2,
                   columnspacing=1.2, borderaxespad=0.2)
    save(fig, "fig_e1")


def _find_e1(res: dict, fam: str, st: str, metric: str, comp: str):
    """E1 results are keyed differently in the v1 (make_paper_tables) and v2 (xai_tables) sections."""
    key = f"SCOPE-v2 (Swin V2-B)/{st}/{metric}/{comp}" if fam == "e1_v2" else f"ham/swin/{st}/{metric}/{comp}"
    return res.get(key)


def fig_sanity(n: dict) -> None:
    frames = {}
    for key in ("bb-swin", "scope-swin"):
        frames[key] = pd.read_parquet(X.run_dir(key) / "xai" / "sanity_cascading.parquet")
    hi = [("smoothgrad", "SmoothGrad", C[0]), ("gradcampp", "Grad-CAM++", C[1]), ("integrated_gradients", "IG", C[2]),
          ("scope", "SCOPE map", C[3])]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (key, title) in zip(axes, (("bb-swin", "a  Black box (Swin V2-B)"), ("scope-swin", "b  SCOPE-v1 (Swin V2-B)"))):
        d = frames[key]
        lv = d.groupby(["method", "level"]).spearman.mean().unstack(0)
        levels = lv.index.to_numpy()
        names = {m: nm for m, nm, _ in hi}
        for m in lv.columns:
            if m in names:
                continue
            ax.plot(levels, lv[m], color=FAINT, lw=0.8, zorder=1)
        for m, nm, col in hi:
            if m in lv.columns:
                ax.plot(levels, lv[m], color=col, lw=1.4, marker="o", markersize=2.5, zorder=3)
                ax.annotate(nm, (levels[0], lv[m].iloc[0]), xytext=(-4, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=6.3, color=INK)
        ax.axhline(0, color=AXIS, lw=0.7, zorder=0)
        ticks = ["head"] + [f"+{i}" for i in range(1, len(levels))]
        ax.set_xticks(levels, ticks)
        ax.set_xlim(levels[0] - 3.0, levels[-1] + 0.3)
        ax.set_title(title)
    axes[0].set_ylabel("Spearman ρ with the trained map")
    fig.supxlabel("Parameters randomised: the head, then backbone block groups from the top (cumulative)",
                  fontsize=7.5, color=INK, y=-0.04)
    save(fig, "fig_sanity")


def fig_e4(n: dict) -> None:
    e4 = n["e4"]
    methods = ["attnlrp", "gradient_shap", "integrated_gradients", "smoothgrad", "gradcam_pre", "gradcampp", "gradcam_post",
               "swin_tcam", "layercam_stage3", "scope"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    models = [("bb", "Black box"), ("scope", "SCOPE-v1"), ("scope-v2", "SCOPE-v2")]
    present = set()
    for ax, art in zip(axes, ("ink", "ruler")):
        for i, m in enumerate(methods):
            for j, (mk, _) in enumerate(models):
                r = e4.get(f"{art}/{mk}/{m}")
                if r is None:
                    continue
                present.add(mk)
                y = i + (j - 1) * 0.24
                col = MODEL_COLOR[mk]
                ax.plot([r["ratio_lo"], r["ratio_hi"]], [y, y], color=col, lw=1.0)
                ax.scatter([r["ratio"]], [y], s=16, color=col, edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(1, color=INK, lw=0.7, zorder=1)
        area = np.mean([v["area"] for k, v in e4.items() if k.startswith(art + "/")])
        ax.set_title(f"{art.capitalize()} mark (≈{area * 100:.0f}% of the image)", fontweight="normal", fontsize=7.5)
        ax.set_xlabel("Map share on the artifact ÷ artifact area")
        ygrid_off(ax)
    axes[0].set_yticks(range(len(methods)), [X.label(m).replace(" (intrinsic)", " map") for m in methods])
    axes[0].invert_yaxis()
    axes[0].legend(handles=legend_handles([(nm, MODEL_COLOR[k]) for k, nm in models if k in present]), ncol=3,
                   loc="lower left", bbox_to_anchor=(-0.02, 1.07), handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
    save(fig, "fig_e4")


def fig_cd(n: dict) -> None:
    cd = n["cd_ranks"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 3.4), gridspec_kw={"wspace": 1.05})
    for ax, (metric, lab) in zip(axes, (("srg_blur_p16", "SRG (blur, 16 px)"), ("road_gap", "ROAD gap"),
                                        ("am_iou", "AM-IoU"))):
        r = cd[metric]
        ranks = pd.Series(r["mean_rank"]).sort_values()
        best = ranks.iloc[0]
        ax.axvspan(best, best + r["cd"], color=GRID, zorder=0, lw=0)
        for i, (m, v) in enumerate(ranks.items()):
            col = C[0] if m.startswith("egahf_v3") else (MUTED if m not in X.CONTROLS else FAINT)
            ax.scatter([v], [i], s=14, color="white" if m in X.CONTROLS else col, edgecolors=col, linewidths=0.9, zorder=3)
        ax.set_yticks(range(len(ranks)), [X.label(m).replace(" (control)", "*") for m in ranks.index], fontsize=6.3)
        ax.set_xlim(0, r["k"] + 1)
        ax.set_xlabel("Mean rank (1 = best)")
        ax.set_title(f"{lab}", fontweight="normal", fontsize=7.5)
        ax.text(best + r["cd"] / 2, -0.8, f"CD = {r['cd']:.1f}", ha="center", va="bottom", fontsize=6.3, color=MUTED)
        ax.set_ylim(len(ranks) - 0.5, -1.3)
        ygrid_off(ax)
    save(fig, "fig_cd")


def fig_gallery(n: dict) -> None:
    """Example maps on four images from the shared expensive subset (same images for every model)."""
    from src.data.cache import open_cache

    sel = pd.read_csv(X.run_dir("bb-swin") / "xai" / "selection_main.csv")
    bb = X.load("bb-swin", {}, str, lambda p: "")
    picks = []
    man_dx = pd.read_parquet(ROOT / "data/registry/manifest.parquet", columns=["image_id", "dataset", "dx"])
    man_dx = man_dx[man_dx.dataset == "ddi"][["image_id", "dx"]]
    ddi_ids = set(sel[sel["set"] == "ext_ddi"].image_id)
    nonflat = set(ddi_ids)
    for key in ("scope-swin", "scope-swin-v2"):
        mp = X._map_index(X.run_dir(key) / "xai", ddi_ids, {"scope"})
        nonflat &= {i for (i, _), v in mp.items() if np.ptp(v) > 1e-6}
    rows = bb.drop_duplicates(["set", "image_id"]).merge(sel[["set", "image_id"]], on=["set", "image_id"])
    rows = rows[rows.expensive]
    for st, cls in (("test", "mel"), ("test", "bcc"), ("ext_ph2", None), ("ext_ddi", None)):
        cand = rows[(rows["set"] == st) & rows.correct & (rows.csm_quality > 0.5)]
        if cls:
            cand = cand[cand.pred_class == cls]
        if st == "ext_ddi":  # few DDI predictions are correct; take a DDI melanoma whose SCOPE maps are not flat
            cand = rows[(rows["set"] == st)].merge(man_dx, on="image_id")
            cand = cand[(cand.dx == "mel") & cand.image_id.isin(nonflat)]
        cand = cand.sort_values("image_id")
        if len(cand):
            picks.append(cand.iloc[len(cand) // 2])
    cols = [("gradcam_post", "Grad-CAM", "bb-swin"), ("swin_tcam", "Swin-TCAM", "bb-swin"),
            ("egahf_v3[swin_tcam]", "EG-HAF v3", "bb-swin"), ("integrated_gradients", "IG", "bb-swin"),
            ("lime_grid", "LIME", "bb-swin"), ("attnlrp", "AttnLRP", "bb-swin"), ("scope", "SCOPE-v1", "scope-swin"),
            ("scope", "SCOPE-v2", "scope-swin-v2")]
    ids = {p.image_id for p in picks}
    maps = {}
    for key in ("bb-swin", "scope-swin", "scope-swin-v2"):
        maps[key] = X._map_index(X.run_dir(key) / "xai", ids, {c[0] for c in cols})
    man = pd.read_parquet(ROOT / "data/registry/manifest.parquet", columns=["image_id", "dataset", "cache_idx", "dx"])
    images, masks = open_cache(ROOT / "data" / "cache")
    fig, axes = plt.subplots(len(picks), len(cols) + 1, figsize=(FULL, FULL / (len(cols) + 1) * len(picks) * 1.07),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    set_name = {"test": "HAM10000", "ext_ph2": "PH2", "ext_ddi": "DDI"}
    import torch
    import torch.nn.functional as F
    for r, p in enumerate(picks):
        dataset = {"test": "ham10000", "ext_ph2": "ph2", "ext_ddi": "ddi"}[p["set"]]
        row = man[(man.image_id == p.image_id) & (man.dataset == dataset)].iloc[0]
        img = torch.as_tensor(np.asarray(images[int(row.cache_idx)])).permute(2, 0, 1)[None].float()
        img = F.interpolate(img, size=(224, 224), mode="bilinear", antialias=True)[0].permute(1, 2, 0).numpy() / 255
        msk = np.asarray(masks[int(row.cache_idx)])
        lesion = (msk & 1).astype(float)
        lesion = F.interpolate(torch.as_tensor(lesion)[None, None], size=(224, 224), mode="nearest")[0, 0].numpy()
        ax = axes[r, 0]
        ax.imshow(img)
        if lesion.any():
            ax.contour(lesion, levels=[0.5], colors="white", linewidths=0.6)
        ax.set_ylabel(f"{set_name[p['set']]}\n{row.dx}", fontsize=6.5, color=INK, rotation=0, ha="right", va="center")
        for c, (m, title, key) in enumerate(cols, start=1):
            ax = axes[r, c]
            mp = maps[key].get((p.image_id, m))
            if mp is not None:
                mp = np.nan_to_num(mp)
                lo, hi = np.percentile(mp, [1, 99.5])
                mp = np.clip((mp - lo) / max(hi - lo, 1e-8), 0, 1)
                up = F.interpolate(torch.as_tensor(mp)[None, None], size=(224, 224), mode="bilinear")[0, 0].numpy()
                ax.imshow(np.clip(up, 0, 1), cmap=SEQ, vmin=0, vmax=1)
                if lesion.any():
                    ax.contour(lesion, levels=[0.5], colors=INK, linewidths=0.5)
            if r == 0:
                ax.set_title(title, fontsize=6.5, fontweight="normal", loc="center")
        axes[0, 0].set_title("Image", fontsize=6.5, fontweight="normal", loc="center")
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "fig_gallery")


FIGS = {"accuracy": fig_accuracy, "external": fig_external, "concepts": fig_concepts, "xai_map": fig_xai_map,
        "e1": fig_e1, "sanity": fig_sanity, "e4": fig_e4, "cd": fig_cd, "gallery": fig_gallery}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    args = ap.parse_args(argv)
    n = numbers()
    for name in args.only:
        FIGS[name](n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
