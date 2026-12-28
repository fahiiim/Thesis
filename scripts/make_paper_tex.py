"""LaTeX inputs for the manuscript (CPU only): paper/generated/values.tex and paper/generated/tab_*.tex.

Every number quoted in the text comes from paper/tables/numbers.json or the section CSVs through a key, written in
the manuscript as \\val{key}. A missing key prints a bold "??" instead of failing silently.

    python -m scripts.make_paper_tables && python -m scripts.make_paper_tex
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "paper" / "tables"
GEN = ROOT / "paper" / "generated"
V: dict[str, str] = {}


def m(x: float) -> str:
    """Typeset minus signs as math minus."""
    return x.replace("-", "\\textminus{}") if isinstance(x, str) else x


def f(x: float, d: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if round(x, d) == 0:
        x = 0.0  # no negative zero
    return m(f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def ci(lo: float, hi: float, d: int = 1, scale: float = 1.0) -> str:
    return f"{f(lo * scale, d)} to {f(hi * scale, d)}"


def pm(s: str) -> str:
    """'77.0 ± 1.1' -> '77.0\\,$\\pm$\\,1.1'."""
    s = str(s)
    return m(s.replace(" ± ", "\\,$\\pm$\\,")) if s not in ("nan", "") else "--"


def put(key: str, value) -> None:
    V[key] = value if isinstance(value, str) else str(value)


def pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# --------------------------------------------------------------------------------------------------------------------
def values(n: dict) -> None:
    from scripts.xai_tables import label as mlabel  # noqa: E402

    # classification
    for p, fams in n["classification"].items():
        for fam, rec in fams.items():
            for k, (mean, sd) in rec["mean_sd"].items():
                scale = 1 if k in ("macro_auroc", "nll", "brier", "decision_residual_share") else 100
                d = 3 if scale == 1 else 1
                put(f"cls.{p}.{fam}.{k}", f(mean * scale, d))
                put(f"cls.{p}.{fam}.{k}.pm", f(mean * scale, d) + ("" if np.isnan(sd) else f"\\,$\\pm$\\,{f(sd * scale, d)}"))
    # E3 (fractions -> points)
    for fam in ("e3", "e3_raw", "e3_alt", "e3_v2", "e3_v2_raw"):
        for key, r in n.get(fam, {}).get("results", {}).items():
            k = f"{fam}.{key.replace('/', '.')}"
            put(k + ".diff", f(100 * r["diff"], 2, sign=True))
            put(k + ".ci", ci(r["lo"], r["hi"], 2, 100))
    # external
    for p, cohorts in n["external"].items():
        for coh, fams in cohorts.items():
            for fam, rec in fams.items():
                for k, (mean, sd) in rec["mean_sd"].items():
                    if k in ("n_total", "n_labelled"):
                        put(f"ext.{p}.{coh}.{fam}.{k}", f"{int(mean):,}".replace(",", "{,}"))
                        continue
                    scale, d = (100, 1) if k in ("bal_acc", "bal_acc_raw", "mel_sens") else (1, 3)
                    put(f"ext.{p}.{coh}.{fam}.{k}", f(mean * scale, d))
    # E2 concept AUROC
    for fam in ("e2_concepts", "e2_concepts_v2"):
        res, adj = n[fam]["results"], n[fam]["p_holm"]
        for key, r in res.items():
            k = f"{fam}.{key.replace('/', '.').replace(' ', '_')}"
            put(k + ".diff", f(r["diff"], 3, sign=True))
            put(k + ".ci", ci(r["lo"], r["hi"], 3))
            put(k + ".p", pval(adj[key]))
    for fam, tab in (("e2_concepts", "e2_concepts.csv"), ("e2_concepts_v2", "e2_concepts_v2.csv")):
        t = pd.read_csv(TAB / tab)
        for _, r in t.iterrows():
            put(f"{fam}.{r.protocol}.{r.cohort}.scope", pm(r.scope).split("\\,")[0])
            put(f"{fam}.{r.protocol}.{r.cohort}.{r.versus.replace(' ', '_')}.comp", pm(r.comparator).split("\\,")[0])
    # E1
    e1 = n["e1"]["results"]
    put("e1.v1.ncomp", len(e1))
    put("e1.v1.nsup", sum(bool(r.get("superior")) for r in e1.values()))
    for key, r in e1.items():
        k = "e1." + key.replace("/", ".").replace(" ", "_")
        put(k + ".diff", f(r["diff"], 2, sign=True))
        put(k + ".ci", ci(r["lo"], r["hi"], 2))
    v2 = n["e1_v2"]
    main = {k: r for k, r in v2.items() if not k.startswith("v2_minus_v1")}
    put("e1.v2.ncomp", len(main))
    put("e1.v2.nsup", sum(bool(r.get("superior")) for r in main.values()))
    best = pd.Series([r.get("best") or r.get("best_posthoc") for r in list(e1.values()) + list(main.values())]).value_counts()
    put("e1.lime.share", f"{best.get('lime_grid', 0)}")
    put("e1.all.n", f"{len(e1) + len(main)}")
    for key, r in v2.items():
        k = "e1v2." + key.replace("SCOPE-v2 (Swin V2-B)/", "").replace("/", ".").replace(" ", "_")
        put(k + ".diff", f(r["diff"], 2, sign=True))
        put(k + ".ci", ci(r["lo"], r["hi"], 2))
        if "a" in r:
            put(k + ".a", f(r["a"], 2))
            put(k + ".b", f(r["b"], 2))
    for key, r in n["e1_nonpert"].items():
        k = "e1np." + key.replace("nonpert/", "").replace(" (Swin V2-B)", "").replace("/", ".").replace(" ", "_")
        put(k + ".diff", f(r["diff"], 2, sign=True))
        put(k + ".ci", ci(r["lo"], r["hi"], 2))
        put(k + ".best", mlabel(r.get("best", "")).replace(" (intrinsic)", ""))
        put(k + ".sup", "yes" if r.get("superior") else "no")
    # EG-HAF
    eg = pd.read_csv(TAB / "egahf.csv")
    v3 = eg[eg.variant == "egahf_v3"]
    am, srg, road = (v3[v3.metric == x] for x in ("AM-IoU", "SRG (blur, 16 px)", "ROAD gap"))
    put("egahf.am.n", len(am))
    put("egahf.am.nsig", int(((am.p_holm < 0.05) & (am.difference > 0)).sum()))
    put("egahf.am.min", f(am.difference.min(), 3))
    put("egahf.am.max", f(am.difference.max(), 3))
    put("egahf.srg.n", len(srg))
    put("egahf.srg.nni", int((srg["srg_noninferior_0.02"] == "yes").sum()))
    put("egahf.srg.nup", int(((srg.p_holm < 0.05) & (srg.difference > 0)).sum()))
    put("egahf.srg.ndown", int(((srg.p_holm < 0.05) & (srg.difference < 0)).sum()))
    put("egahf.road.n", len(road))
    put("egahf.road.nup", int(((road.p_holm < 0.05) & (road.difference > 0)).sum()))
    put("egahf.road.ndown", int(((road.p_holm < 0.05) & (road.difference < 0)).sum()))
    put("egahf.exact", f(100 * v3.anchoring_exact.min(), 0))
    nn = n["egahf"]
    for key, r in nn.items():
        k = "egahf." + key.replace("/", ".")
        put(k + ".diff", f(r["diff"], 3, sign=True))
        put(k + ".ci", ci(r["lo"], r["hi"], 3))
        put(k + ".a", f(r["a"], 3))
        put(k + ".b", f(r["b"], 3))
    # E4
    for key, r in n["e4"].items():
        k = "e4." + key.replace("/", ".")
        put(k + ".ratio", f(r["ratio"], 2))
        put(k + ".ci", ci(r["ratio_lo"], r["ratio_hi"], 2))
        put(k + ".energy", f(100 * r["energy"], 1))
        put(k + ".area", f(100 * r["area"], 1))
        put(k + ".flip", f(100 * r["flip_rate"], 0))
        vs = r.get("vs_gradcam") or {}
        if vs:
            put(k + ".vs", f(100 * vs["diff"], 1, sign=True))
            put(k + ".vsci", ci(vs["lo"], vs["hi"], 1, 100))
    ratios: dict[str, list[float]] = {}
    for key, r in n["e4"].items():
        ratios.setdefault(key.split("/")[2], []).append(r["ratio"])
    for meth, rs in ratios.items():  # range over every shortcut model the method ran on
        put(f"e4.range.{meth}", f"{f(min(rs), 1)}--{f(max(rs), 1)}")
    put("e4.nmodels", len({key.rsplit("/", 1)[0] for key in n["e4"]}))
    # sanity, robustness, flat maps, ranks
    for key, lv in n["sanity"].items():
        k = "san." + key.replace("/", ".")
        if key.startswith("cascading"):
            levels = sorted(lv, key=int)
            put(k + ".head", f(lv[levels[0]], 2))
            put(k + ".all", f(lv[levels[-1]], 2))
        else:
            put(k, f(lv["mean"], 2))
    for key, r in n["robustness"].items():
        put("rob." + key.replace("/", "."), f(r["mean"], 2))
    for key, r in n["flat_maps"].items():
        put("flat." + key.replace("/", "."), f(100 * r["flat"], 0))
    for metric, r in n["cd_ranks"].items():
        put(f"cd.{metric}.cd", f(r["cd"], 1))
        put(f"cd.{metric}.k", r["k"])
        put(f"cd.{metric}.blocks", r["n_blocks"])
        put(f"cd.{metric}.chi2", f(r["friedman_chi2"], 1))
        exp = int(np.floor(np.log10(r["p"]))) if r["p"] > 0 else -300
        put(f"cd.{metric}.p", f"$10^{{{exp + 1}}}$")
        for meth, rank in r["mean_rank"].items():
            put(f"cd.{metric}.rank.{meth}", f(rank, 1))
    # ablations
    for key, r in n["ablations"].items():
        version, label = key.split("/", 1)
        k = f"abl.{version}." + re.sub(r"[^a-z]+", "_", label.lower()).strip("_")
        put(k + ".diff", f(100 * r["diff"], 1, sign=True))
        put(k + ".ci", ci(r["lo"], r["hi"], 1, 100))
        shares = [s for s in r.get("residual_share", []) if s is not None]
        if shares:
            put(k + ".share", f(float(np.mean(shares)), 2))
    # LOSO
    lo = pd.read_csv(TAB / "loso.csv")
    for _, r in lo.iterrows():
        k = f"loso.{r['source left out']}.{r.model.replace(' ', '_').lower()}"
        put(k + ".internal", f(r["internal test"], 1))
        put(k + ".heldout", f(r["on held-out source"], 1))
        put(k + ".drop", f(r["drop"], 1))
        if isinstance(r["SCOPE - black box (held-out)"], str):
            d, c = r["SCOPE - black box (held-out)"].split(" ", 1)
            put(k + ".diff", m(d))
            put(k + ".ci", m(c.strip("[]").replace(", ", " to ")))
    # fairness
    fa = pd.read_csv(TAB / "fairness.csv")
    fams = {"Black box (Swin V2-B)": "bb-swin", "SCOPE (Swin V2-B)": "scope-swin", "SCOPE-v2 (Swin V2-B)": "scope-swin-v2",
            "Joint CBM (Swin V2-B)": "cbm-swin", "Joint CBM-v2 (Swin V2-B)": "cbm-swin-v2"}
    for _, r in fa.iterrows():
        if r.model in fams:
            for c in ("auroc", "auroc_fst12", "auroc_fst34", "auroc_fst56"):
                put(f"fair.{r.protocol}.{fams[r.model]}.{c}", pm(r[c]).split("\\,")[0])
    # data
    for k, v in data_counts().items():
        put(k, v)


def data_counts() -> dict:
    out = {}
    for p, d in (("ham", ROOT / "runs/phase2/bb-swin-ham-s1"), ("isic19", ROOT / "runs/phase3/bb-swin-isic19-s1")):
        for part in ("train", "val", "cal", "test"):
            fr = pd.read_parquet(d / f"preds_{part}.parquet", columns=["group_id"])
            out[f"data.{p}.{part}.n"] = f"{len(fr):,}".replace(",", "{,}")
            out[f"data.{p}.{part}.groups"] = f"{fr.group_id.nunique():,}".replace(",", "{,}")
    return out


# --------------------------------------------------------------------------------------------------------------------
def booktabs(frame: pd.DataFrame, colspec: str, header: list[str], name: str, groups: str | None = None) -> None:
    lines = ["\\begin{tabular}{" + colspec + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    prev = None
    for _, r in frame.iterrows():
        cells = [str(x) for x in r.tolist()]
        if groups is not None and prev is not None and r[groups] != prev:
            lines.append("\\addlinespace[2pt]")
        prev = r[groups] if groups is not None else None
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


PROT = {"ham": "HAM10000", "isic19": "ISIC 2019"}
COHORT = {"ext_isic2019_bcn": "ISIC 2019-BCN", "ext_isic2019_msk": "MSK", "ext_bcn20000": "BCN20000",
          "ext_isic2020": "ISIC 2020", "ext_ph2": "PH2", "ext_derm7pt": "Derm7pt", "ext_ddi": "DDI"}
MODEL = {"SCOPE (Swin V2-B)": "SCOPE-v1 (Swin V2-B)", "SCOPE (ConvNeXt-B)": "SCOPE-v1 (ConvNeXt-B)",
         "SCOPE, no residual penalty (Swin V2-B)": "SCOPE-v1, no residual penalty"}


def tables(n: dict) -> None:
    # classification
    t = pd.read_csv(TAB / "classification.csv")
    rows = pd.DataFrame({
        "p": t.protocol.map(PROT), "model": t.model.replace(MODEL), "seeds": t.seeds,
        "bal": t.bal_acc.map(pm), "raw": t.bal_acc_raw.map(pm), "auc": t.macro_auroc.map(pm), "mel": t.mel_sens.map(pm),
        "ece": t.ece.map(pm), "share": t.decision_residual_share.fillna("").map(lambda s: pm(s) if s else "--")})
    rows.loc[rows.p.duplicated(), "p"] = ""
    booktabs(rows, "llcccccccc".replace("cccccccc", "ccccccc"),
             ["Protocol", "Model", "Seeds", "Bal.\\ acc.", "Bal.\\ acc.\\ (raw)", "Macro AUROC", "Mel.\\ sens.", "ECE",
              "Residual share"], "classification")
    # E3
    rows = []
    for fam, lab in (("e3", "SCOPE-v1"), ("e3_v2", "SCOPE-v2")):
        for rule, rlab in (("", "balanced BCTS"), ("_raw", "raw argmax")):
            for key, r in n.get(fam + rule, {}).get("results", {}).items():
                p, bb, seed = key.split("/")
                adj = n[fam + rule]["p_holm"].get(f"{p}/{bb}")
                primary = seed == "pooled" or (seed == "s1" and bb == "convnext")
                rows.append({"model": lab, "rule": rlab, "p": PROT[p], "bb": {"swin": "Swin V2-B", "convnext": "ConvNeXt-B"}[bb],
                             "cmp": "pooled, 3 seeds" if seed == "pooled" else f"seed {seed[1:]}",
                             "diff": f(100 * r["diff"], 2, sign=True), "ci": ci(r["lo"], r["hi"], 2, 100),
                             "ni": "yes" if r.get("noninferior") else "no",
                             "ph": pval(adj) if (primary and adj is not None) else ""})
    booktabs(pd.DataFrame(rows), "lllllrlcc", ["Model", "Decision rule", "Protocol", "Backbone", "Comparison",
                                               "Difference", "95\\% CI", "Non-inferior", "Holm $p$"], "e3", groups="rule")
    # external (HAM10000-trained Swin models)
    t = pd.read_csv(TAB / "external.csv")
    keep = ["Black box (Swin V2-B)", "SCOPE (Swin V2-B)", "SCOPE-v2 (Swin V2-B)", "Joint CBM (Swin V2-B)",
            "Joint CBM-v2 (Swin V2-B)", "Post-hoc CBM (Swin V2-B)", "Black box (ConvNeXt-B)", "SCOPE (ConvNeXt-B)",
            "B-cos ViT-B", "PIP-Net (ConvNeXt-T)"]
    for p in ("ham", "isic19"):
        s = t[(t.protocol == p) & t.model.isin(keep) & (t.cohort != "ext_isic2019_bcn")]
        cohorts = [c for c in COHORT if c in set(s.cohort)]
        rows = []
        for mdl in keep:
            r = {"model": MODEL.get(mdl, mdl)}
            for c in cohorts:
                x = s[(s.model == mdl) & (s.cohort == c)]
                r[c] = (pm(x.iloc[0].bal_acc).split("\\,")[0] + " / " + pm(x.iloc[0].macro_auroc).split("\\,")[0]) if len(x) else "--"
            rows.append(r)
        booktabs(pd.DataFrame(rows), "l" + "c" * len(cohorts), ["Model"] + [COHORT[c] for c in cohorts], f"external_{p}")
    # E2
    rows = []
    for tab, fam in (("e2_concepts.csv", "v1"), ("e2_concepts_v2.csv", "v2")):
        t = pd.read_csv(TAB / tab)
        for _, r in t.iterrows():
            rows.append({"scope": "SCOPE-v1" if fam == "v1" else "SCOPE-v2", "p": PROT[r.protocol], "c": COHORT[r.cohort],
                         "k": r.concepts, "n": r.n_images, "vs": r.versus.replace("joint", "Joint").replace("post-hoc", "Post-hoc"),
                         "s": pm(r.scope), "cmp": pm(r.comparator), "d": m(str(r.difference)),
                         "ci": m(str(r.ci95).strip("[]").replace(", ", " to ")), "ph": pval(float(r.p_holm))})
    t = pd.DataFrame(rows)
    booktabs(t, "llllrrlccrlc", ["Model", "Protocol", "Cohort", "Concepts", "Images", "Versus", "SCOPE", "Comparator",
                                 "Difference", "95\\% CI", "Holm $p$"][:11] if False else
             ["Model", "Protocol", "Cohort", "$K$", "$n$", "Versus", "SCOPE", "Comparator", "Difference", "95\\% CI",
              "Holm $p$"], "e2", groups="scope")
    fix_colspec("e2", "lllrrlccrlc")
    # E1 (compact: same-model comparison and black-box twin, both versions, Swin, HAM10000)
    rows = []
    sets = [("test", "HAM10000 test"), ("ext_ph2", "PH2"), ("ext_derm7pt", "Derm7pt"), ("ext_isic2019_msk", "MSK"),
            ("ext_bcn20000", "BCN20000"), ("ext_ddi", "DDI")]
    from scripts.xai_tables import label as mlabel  # noqa: E402
    for ver, res, tmpl in (("SCOPE-v1", n["e1"]["results"], "ham/swin/{s}/{m}/{c}"),
                           ("SCOPE-v2", n["e1_v2"], "SCOPE-v2 (Swin V2-B)/{s}/{m}/{c}")):
        for s, slab in sets:
            r = {"ver": ver, "set": slab}
            for met in ("srg_blur_p16", "road_gap"):
                for comp, short in (("same SCOPE model", "same"), ("black-box twin", "twin")):
                    x = res.get(tmpl.format(s=s, m=met, c=comp))
                    r[f"{met}.{short}"] = f"{f(x['diff'], 2, sign=True)} ({ci(x['lo'], x['hi'], 2)})" if x else "--"
            rows.append(r)
    booktabs(pd.DataFrame(rows), "llllll", ["Model", "Cohort", "SRG, same model", "SRG, black-box twin",
                                            "ROAD, same model", "ROAD, black-box twin"], "e1", groups="ver")
    # EG-HAF v3 summary per model x input
    eg = pd.read_csv(TAB / "egahf.csv")
    v3 = eg[eg.variant == "egahf_v3"]
    rows = []
    order = ["bb-swin", "scope-swin", "scope-swin-v2", "bb-convnext", "scope-convnext", "bb-swin-isic19", "scope-swin-isic19"]
    names = {"bb-swin": "Black box (Swin)", "scope-swin": "SCOPE-v1 (Swin)", "scope-swin-v2": "SCOPE-v2 (Swin)",
             "bb-convnext": "Black box (ConvNeXt)", "scope-convnext": "SCOPE-v1 (ConvNeXt)",
             "bb-swin-isic19": "Black box (Swin), ISIC 2019$^\\ast$", "scope-swin-isic19": "SCOPE-v1 (Swin), ISIC 2019$^\\ast$"}
    for key in order:
        for neural in ("Grad-CAM", "Swin-TCAM"):
            g = v3[(v3.model_key == key) & (v3.neural == neural)]
            if g.empty:
                continue
            a, s_, rd = (g[g.metric == x] for x in ("AM-IoU", "SRG (blur, 16 px)", "ROAD gap"))

            def rng(x):
                return f"{f(x.difference.min(), 3, True)} to {f(x.difference.max(), 3, True)}" if len(x) > 1 else f(x.difference.iloc[0], 3, True)

            def cnt(x, sign):
                return int(((x.p_holm < 0.05) & (np.sign(x.difference) == sign)).sum())
            rows.append({"model": names[key], "input": "TCAM" if neural == "Swin-TCAM" else neural,
                         "am": rng(a), "amsig": f"{cnt(a, 1)}/{len(a)}", "srg": rng(s_),
                         "ni": f"{int((s_['srg_noninferior_0.02'] == 'yes').sum())}/{len(s_)}",
                         "road": f"{cnt(rd, 1)} / {cnt(rd, -1)} of {len(rd)}"})
    booktabs(pd.DataFrame(rows), "lllclcc", ["Model", "Input map", "$\\Delta$AM-IoU (range)", "Better (Holm)",
                                             "$\\Delta$SRG (range)", "SRG non-inf.", "ROAD better / worse"], "egahf",
             groups="model")
    # E4 (energy/area per method x model)
    e4 = n["e4"]
    methods = ["attnlrp", "gradient_shap", "integrated_gradients", "smoothgrad", "gradcam_pre", "gradcampp", "gradcam_post",
               "hirescam", "swin_tcam", "layercam_stage3", "scope"]
    models = [("bb", "BB"), ("scope", "v1"), ("scope-v2", "v2")]
    present = [(k, lab) for k, lab in models if any(key.split("/")[1] == k for key in e4)]
    rows = []
    for meth in methods:
        r = {"m": mlabel(meth).replace(" (intrinsic)", " map")}
        for art in ("ink", "ruler"):
            for k, lab in present:
                x = e4.get(f"{art}/{k}/{meth}")
                r[f"{art}.{k}"] = f(x["ratio"], 2) if x else "--"
        rows.append(r)
    flips = []
    for art in ("ink", "ruler"):
        for k, lab in present:
            anyk = next((v for key, v in e4.items() if key.startswith(f"{art}/{k}/")), None)
            flips.append(f(100 * anyk["flip_rate"], 0) + "\\%" if anyk else "--")
    rows.append({"m": "\\midrule Flip rate", **{f"c{i}": v for i, v in enumerate(flips)}})
    t = pd.DataFrame(rows[:-1])
    lines_flip = "Flip rate & " + " & ".join(flips) + " \\\\"
    hdr = ["Method"] + [f"{lab}" for art in ("ink", "ruler") for _, lab in present]
    booktabs(t, "l" + "c" * (2 * len(present)), hdr, "e4")
    path = GEN / "tab_e4.tex"
    body = path.read_text().replace("\\bottomrule", "\\midrule\n" + lines_flip + "\n\\bottomrule")
    group = " & " + " & ".join([f"\\multicolumn{{{len(present)}}}{{c}}{{{a}}}" for a in ("Ink", "Ruler")]) + " \\\\\n"
    rule = "".join(f"\\cmidrule(lr){{{2 + i * len(present)}-{1 + (i + 1) * len(present)}}}" for i in range(2)) + "\n"
    body = body.replace("\\toprule\n", "\\toprule\n" + group + rule, 1)
    path.write_text(body)
    # ablations
    t = pd.read_csv(TAB / "ablations.csv")
    rows = pd.DataFrame({"v": t.version.str.replace(" (seed 1, exploratory)", "$^\\dagger$", regex=False)
                         .str.replace(" (3 seeds)", "", regex=False), "a": t.ablation,
                         "ref": t.bal_acc_reference.map(pm), "abl": t.bal_acc_ablation.map(pm),
                         "d": t.difference.map(lambda x: f(float(x), 2, True)),
                         "ci": t.ci95.map(lambda s: m(s.strip("[]").replace(", ", " to "))),
                         "mel": t.mel_sens.map(pm), "share": t.residual_share.fillna("").map(lambda s: pm(s) if s else "--")})
    booktabs(rows, "llcccccc", ["Version", "Ablation", "Reference", "Ablated", "Difference", "95\\% CI", "Mel.\\ sens.",
                                "Residual share"], "ablations", groups="v")
    # sanity + robustness
    s = pd.read_csv(TAB / "sanity.csv")
    rb = pd.read_csv(TAB / "robustness.csv")
    rows = []
    for mdl in ("Black box (Swin V2-B)", "SCOPE-v1 (Swin V2-B)"):
        cas = s[(s.test == "cascading") & (s.model == mdl)].set_index("method")
        lab = s[(s.test == "label randomisation") & (s.model == mdl)].set_index("method")
        rr = rb[rb.model == mdl].set_index("method")
        for meth in cas.index:
            rows.append({"model": mdl.replace(" (Swin V2-B)", ""), "m": meth, "head": f(cas.loc[meth, "head_only"], 2),
                         "all": f(cas.loc[meth, "all_layers"], 2),
                         "label": f(lab.loc[meth, "all_layers"], 2) if meth in lab.index else "--",
                         "ms": f(rr.loc[meth, "max_sensitivity"], 2) if meth in rr.index else "--"})
    booktabs(pd.DataFrame(rows), "llcccc", ["Model", "Method", "Head randomised", "All randomised", "Label permutation",
                                           "Max-sensitivity"], "sanity", groups="model")
    # flat maps
    t = pd.read_csv(TAB / "flat_maps.csv")
    t = t[t.method.str.contains("intrinsic")]
    cols = [c for c in t.columns if c not in ("model", "method")]
    rows = pd.DataFrame({"m": t.model, **{c: t[c].map(lambda x: f(100 * x, 1)) for c in cols}})
    booktabs(rows, "l" + "c" * len(cols), ["Model (own map)"] + cols, "flat")
    # LOSO
    t = pd.read_csv(TAB / "loso.csv")
    src = {"ham": "HAM10000", "bcn": "BCN", "msk": "MSK"}
    rows = pd.DataFrame({"s": t["source left out"].map(src), "m": t.model.str.replace("SCOPE", "SCOPE-v1"),
                         "i": t["internal test"].map(lambda x: f(x, 1)), "h": t["on held-out source"].map(lambda x: f(x, 1)),
                         "d": t["drop"].map(lambda x: f(x, 1, True)),
                         "x": t["SCOPE - black box (held-out)"].fillna("").map(lambda s: m(s.replace("[", "(").replace("]", ")").replace(", ", " to ")) if s else "")})
    rows.loc[rows.s.duplicated(), "s"] = ""
    booktabs(rows, "llcccl", ["Source left out", "Model", "Internal test", "Held-out source", "Drop",
                              "SCOPE $-$ black box (95\\% CI)"], "loso")
    # fairness
    t = pd.read_csv(TAB / "fairness.csv")
    t = t[t.model.isin(["Black box (Swin V2-B)", "SCOPE (Swin V2-B)", "SCOPE-v2 (Swin V2-B)", "Joint CBM (Swin V2-B)",
                        "Joint CBM-v2 (Swin V2-B)", "B-cos ViT-B", "PIP-Net (ConvNeXt-T)"])]
    rows = pd.DataFrame({"p": t.protocol.map(PROT), "m": t.model.replace(MODEL), "a": t.auroc.map(pm),
                         "a12": t.auroc_fst12.map(pm), "a34": t.auroc_fst34.map(pm), "a56": t.auroc_fst56.map(pm)})
    rows.loc[rows.p.duplicated(), "p"] = ""
    booktabs(rows, "llcccc", ["Protocol", "Model", "All", "FST I--II", "FST III--IV", "FST V--VI"], "fairness")
    # E2 spatial (concept maps)
    t = pd.read_csv(TAB / "e2_maps.csv")
    rows = pd.DataFrame({"c": t.concept, "n": t.n, "v2": t.scope_v2.map(lambda x: f(x, 3)),
                         "v1": t.scope_v1.map(lambda x: f(x, 3)), "d": t.difference.map(lambda x: f(x, 3, True)),
                         "ci": t.ci95.map(lambda s: m(s.strip("[]").replace(", ", " to ")))})
    booktabs(rows, "lrcccc", ["Concept", "$n$", "SCOPE-v2", "SCOPE-v1", "Difference", "95\\% CI"], "e2maps")
    # leaderboard (black box Swin, HAM10000 test)
    t = pd.read_csv(TAB / "xai_leaderboard.csv")
    s = t[(t.model_key == "bb-swin") & (t["set"] == "test")].copy()
    s = s[~s.method.str.startswith("ra_egahf") & ~s.method.str.startswith("egahf[")]
    s = s.sort_values("srg_blur_p16", ascending=False)
    rows = pd.DataFrame({"m": s.method_label, "n": s.n, "srg": s.srg_blur_p16.map(lambda x: f(x, 2)),
                         "road": s.road_gap.map(lambda x: f(x, 3)), "iou": s.am_iou.map(lambda x: f(x, 3)),
                         "auprc": s.auprc.map(lambda x: f(x, 3)), "point": s.pointing.map(lambda x: f(x, 2)),
                         "ms": s.max_sensitivity.map(lambda x: f(x, 2))})
    booktabs(rows, "lrcccccc", ["Method", "$n$", "SRG", "ROAD gap", "AM-IoU", "AUPRC", "Pointing", "Max-sens."],
             "leaderboard")


def fix_colspec(name: str, spec: str) -> None:
    p = GEN / f"tab_{name}.tex"
    s = p.read_text().splitlines()
    s[0] = "\\begin{tabular}{" + spec + "}"
    p.write_text("\n".join(s) + "\n")


def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    n = json.loads((TAB / "numbers.json").read_text())
    values(n)
    lines = ["% Generated by scripts/make_paper_tex.py from paper/tables. Do not edit by hand.",
             "\\makeatletter",
             "\\newcommand{\\val}[1]{\\ifcsname pv@#1\\endcsname\\csname pv@#1\\endcsname\\else\\textbf{??\\detokenize{#1}}\\fi}"]
    for k, v in sorted(V.items()):
        lines.append(f"\\@namedef{{pv@{k}}}{{{v}}}")
    lines.append("\\makeatother")
    (GEN / "values.tex").write_text("\n".join(lines) + "\n")
    tables(n)
    print(f"wrote {len(V)} values and {len(list(GEN.glob('tab_*.tex')))} tables to paper/generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
