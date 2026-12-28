"""Phase 7 XAI tables (CPU only), registered as sections of ``scripts.make_paper_tables``.

  xai_leaderboard  mean faithfulness / localisation / robustness per model x set x method
  egahf            EG-HAF v3 (and v1, RA) minus its neural input, paired per cohort; Holm over cohorts
  e1_v2            E1 for SCOPE-v2 (intrinsic map vs best post-hoc) and SCOPE-v2 minus SCOPE-v1 (paired)
  e1_nonpert       exploratory E1 against the best non-perturbation map (LIME, RISE, Score-CAM removed)
  e2_maps          concept-map AM-IoU against ISIC 2018 attribute masks, SCOPE-v1 vs SCOPE-v2
  e4               planted shortcuts: flip rate, energy on the artifact vs its area, paired difference vs Grad-CAM
  sanity           cascading-randomisation and label-randomisation Spearman correlations
  robustness       max-sensitivity
  cd_ranks         Friedman test and Nemenyi critical difference over cohort x model blocks (Swin models)
  flat_maps        share of explanation maps that are constant over the image (no spatial evidence)

Every statistic is a grouped paired bootstrap over lesion groups (2,000 draws, seed 0), as in the endpoints.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.evaluation.stats import bootstrap_weights, holm, interval, superiority, weighted_mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

XAI_RUNS = {  # key -> (label, run dir)
    "bb-swin": ("Black box (Swin V2-B)", "phase2/bb-swin-ham-s1"),
    "scope-swin": ("SCOPE-v1 (Swin V2-B)", "phase2/scope-swin-ham-s1"),
    "scope-swin-v2": ("SCOPE-v2 (Swin V2-B)", "phase2b/scope-swin-ham-v2-s1"),
    "bb-convnext": ("Black box (ConvNeXt-B)", "phase2/bb-convnext-ham-s1"),
    "scope-convnext": ("SCOPE-v1 (ConvNeXt-B)", "phase2/scope-convnext-ham-s1"),
    "cbm-swin": ("Joint CBM (Swin V2-B)", "phase2/cbm-swin-ham-s1"),
    "bcos-vit": ("B-cos ViT-B", "phase2/bcos-vit-ham-s1"),
    "pipnet-convnext": ("PIP-Net (ConvNeXt-T)", "phase2/pipnet-convnext-ham-s1"),
    "bb-swin-isic19": ("Black box (Swin V2-B), ISIC 2019", "phase3/bb-swin-isic19-s1"),
    "scope-swin-isic19": ("SCOPE-v1 (Swin V2-B), ISIC 2019", "phase3/scope-swin-isic19-s1"),
}
SETS = ["test", "ext_ph2", "ext_derm7pt", "ext_isic2019_msk", "ext_bcn20000", "ext_ddi"]
SET_LABELS = {"test": "HAM10000 test", "ext_ph2": "PH2", "ext_derm7pt": "Derm7pt", "ext_isic2019_msk": "MSK",
              "ext_bcn20000": "BCN20000", "ext_ddi": "DDI"}
METHOD_LABELS = {
    "gradcam_post": "Grad-CAM", "gradcam_pre": "Grad-CAM (pre-LN)", "gradcampp": "Grad-CAM++", "hirescam": "HiResCAM",
    "layercam_stage3": "LayerCAM", "swin_tcam": "Swin-TCAM", "integrated_gradients": "Integrated Gradients",
    "smoothgrad": "SmoothGrad", "gradient_shap": "GradientSHAP", "rise": "RISE", "lime_grid": "LIME",
    "scorecam": "Score-CAM", "attnlrp": "AttnLRP", "scope": "SCOPE (intrinsic)", "bcos": "B-cos (intrinsic)",
    "pipnet": "PIP-Net (intrinsic)", "center_gaussian": "Centre Gaussian (control)",
    "csm_prior": "Lesion prior (control)",
    "egahf[swin_tcam]": "EG-HAF (Swin-TCAM)", "egahf[gradcam_post]": "EG-HAF (Grad-CAM)",
    "ra_egahf[swin_tcam]": "RA-EG-HAF (Swin-TCAM)", "ra_egahf[gradcam_post]": "RA-EG-HAF (Grad-CAM)",
    "egahf_v3[swin_tcam]": "EG-HAF v3 (Swin-TCAM)", "egahf_v3[gradcam_post]": "EG-HAF v3 (Grad-CAM)",
}
CONTROLS = {"center_gaussian", "csm_prior"}
INTRINSIC = {"scope", "bcos", "pipnet"}
PERTURBATION = {"lime_grid", "rise", "scorecam"}  # share the masking mechanism of the faithfulness metrics
METRICS = {"srg_blur_p16": "SRG (blur, 16 px)", "road_gap": "ROAD gap", "am_iou": "AM-IoU", "auprc": "AUPRC",
           "energy_in_mask": "Energy in lesion", "pointing": "Pointing game"}
FAITH = {"srg_blur_p16": "SRG (blur, 16 px)", "road_gap": "ROAD gap"}
SHORTCUTS = {  # key -> (label, run dir)
    "ink/bb": ("Black box", "phase4/shortcut-ink-bb-swin-ham"),
    "ink/scope": ("SCOPE-v1", "phase4/shortcut-ink-scope-swin-ham"),
    "ink/scope-v2": ("SCOPE-v2", "phase4b/shortcut-ink-scope-swin-ham-v2"),
    "ruler/bb": ("Black box", "phase4/shortcut-ruler-bb-swin-ham"),
    "ruler/scope": ("SCOPE-v1", "phase4/shortcut-ruler-scope-swin-ham"),
    "ruler/scope-v2": ("SCOPE-v2", "phase4b/shortcut-ruler-scope-swin-ham-v2"),
}
EGAHF_SRG_MARGIN = 0.02  # PREREGISTRATION: AM-IoU gain "at SRG non-inferiority (margin 0.02 nats)"
E4_REFERENCE = "gradcam_post"  # "Grad-CAM" in the preregistration: post-LayerNorm features, the head's input
_CACHE: dict[str, pd.DataFrame | None] = {}


def set_label(key: str, set_name: str) -> str:
    """The 'test' set is the internal test split of the model's own protocol."""
    return "ISIC 2019 test" if set_name == "test" and key.endswith("isic19") else SET_LABELS[set_name]


def label(m: str) -> str:
    if m.startswith("scope_concept["):
        return "SCOPE concept: " + m[len("scope_concept["):-1].replace("_", " ")
    return METHOD_LABELS.get(m, m)


def run_dir(key: str) -> Path:
    return RUNS / XAI_RUNS[key][1]


def load(key: str, inputs: dict, rel, sha256) -> pd.DataFrame | None:
    """Main-mode records of one run restricted to its frozen selection (one row per set x image x method)."""
    if key not in _CACHE:
        d = run_dir(key) / "xai"
        shards = sorted(d.glob("main_shard_*.parquet"))
        if not shards:
            _CACHE[key] = None
        else:
            for f in shards:
                inputs[rel(f)] = sha256(f)
            sel = pd.read_csv(d / "selection_main.csv")
            frame = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
            frame = frame.merge(sel[["set", "image_id", "expensive"]], on=["set", "image_id"])
            _CACHE[key] = frame.drop_duplicates(["set", "image_id", "method"]).reset_index(drop=True)
    return _CACHE[key]


def two_sided(diff_boot: np.ndarray, point: float) -> dict:
    lo, hi = interval(diff_boot)
    n = np.sum(~np.isnan(diff_boot))
    p = min(1.0, 2 * min(1 + np.sum(diff_boot <= 0), 1 + np.sum(diff_boot >= 0)) / (1 + n))
    return {"diff": float(point), "lo": lo, "hi": hi, "p": float(p)}


def paired(a: pd.Series, b: pd.Series, groups: pd.Series, n_boot: int, test: str = "two") -> dict:
    """Paired bootstrap of mean(a - b) over images present in both (index = image_id)."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if j.empty:
        return {}
    diff = (j.a - j.b).to_numpy()
    w = bootstrap_weights(groups.reindex(j.index).to_numpy(), n_boot, seed=0)
    boot = weighted_mean(diff, w)
    res = superiority(boot, float(diff.mean())) if test == "sup" else two_sided(boot, float(diff.mean()))
    return {**res, "n": int(len(j)), "a": float(j.a.mean()), "b": float(j.b.mean())}


def mean_ci(values: pd.Series, groups: pd.Series, n_boot: int) -> tuple[float, float, float]:
    v = values.dropna()
    if v.empty:
        return np.nan, np.nan, np.nan
    w = bootstrap_weights(groups.reindex(v.index).to_numpy(), n_boot, seed=0)
    lo, hi = interval(weighted_mean(v.to_numpy(), w))
    return float(v.mean()), lo, hi


def _groups(frame: pd.DataFrame) -> pd.Series:
    return frame.drop_duplicates("image_id").set_index("image_id").group_id


def _fmt_ci(r: dict, digits: int = 3) -> str:
    return f"[{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]"


def _write(frame: pd.DataFrame, out_dir: Path, stem: str, caption: str) -> None:
    if frame.empty:
        return
    frame.to_csv(out_dir / f"{stem}.csv", index=False)
    (out_dir / f"{stem}.md").write_text(f"{caption}\n\n{frame.to_markdown(index=False)}\n")


# --------------------------------------------------------------------------------------------------------------------
def xai_leaderboard(inputs, numbers, out_dir, rel, sha256) -> list[str]:
    rows, notes = [], []
    for key, (mlabel, _) in XAI_RUNS.items():
        df = load(key, inputs, rel, sha256)
        if df is None:
            notes.append(f"xai_leaderboard: no records for {key}")
            continue
        rob = run_dir(key) / "xai" / "robustness.parquet"
        rob_mean = {}
        if rob.exists():
            inputs[rel(rob)] = sha256(rob)
            rob_mean = pd.read_parquet(rob).groupby("method").max_sensitivity.mean().to_dict()
        for (set_name, method), g in df.groupby(["set", "method"]):
            r = {"model": mlabel, "model_key": key, "set": set_name, "method": method, "method_label": label(method),
                 "n": int(g.image_id.nunique())}
            for m in METRICS:
                r[m] = float(g[m].mean()) if m in g and g[m].notna().any() else np.nan
            r["max_sensitivity"] = rob_mean.get(method, np.nan) if set_name == "test" else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    numbers["xai_leaderboard"] = {f"{r['model_key']}/{r['set']}/{r['method']}":
                                  {m: r[m] for m in [*METRICS, "max_sensitivity", "n"]} for r in t.to_dict("records")}
    _write(t.round(4), out_dir, "xai_leaderboard",
           "Mean explanation metrics per model, XAI set and method (seed 1). LIME, RISE and Score-CAM ran on the "
           "preregistered expensive subset (150 images per set); max-sensitivity on 200 HAM10000 test images.")
    return notes


def egahf(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    rows, results, notes = [], {}, []
    for key in ("bb-swin", "scope-swin", "scope-swin-v2", "bb-convnext", "scope-convnext", "bb-swin-isic19",
                "scope-swin-isic19"):
        df = load(key, inputs, rel, sha256)
        if df is None:
            continue
        for neural in ("swin_tcam", "gradcam_post"):
            for variant in ("egahf_v3", "egahf", "ra_egahf"):
                fused = f"{variant}[{neural}]"
                if fused not in set(df.method):
                    continue
                for metric in ("am_iou", "srg_blur_p16", "road_gap"):
                    fam_rows, pvals = [], {}
                    for set_name in [s for s in SETS if s in set(df["set"])]:
                        s = df[df["set"] == set_name]
                        a = s[s.method == fused].set_index("image_id")[metric]
                        b = s[s.method == neural].set_index("image_id")[metric]
                        if a.notna().sum() == 0:
                            continue
                        res = paired(a, b, _groups(s), n_boot)
                        k = f"{key}/{fused}/{metric}/{set_name}"
                        results[k] = res
                        pvals[k] = res["p"]
                        exact = s[s.method == fused][f"v3_exact[{neural}]"].mean() if variant == "egahf_v3" and \
                            f"v3_exact[{neural}]" in s else np.nan
                        fam_rows.append({"model": XAI_RUNS[key][0], "model_key": key, "fused": label(fused),
                                         "variant": variant, "neural": label(neural), "metric": METRICS[metric],
                                         "set": set_label(key, set_name), "n": res["n"], "neural_mean": round(res["b"], 4),
                                         "fused_mean": round(res["a"], 4), "difference": round(res["diff"], 4),
                                         "ci95": _fmt_ci(res, 4), "p": res["p"], "anchoring_exact": exact,
                                         # the method's preregistered claim: SRG non-inferior at margin 0.02 nats
                                         "srg_noninferior_0.02": ("yes" if res["lo"] > -EGAHF_SRG_MARGIN else "no")
                                         if metric == "srg_blur_p16" else "", "_k": k})
                        res["srg_noninferior"] = bool(res["lo"] > -EGAHF_SRG_MARGIN) if metric == "srg_blur_p16" else None
                    adj = holm(pvals) if pvals else {}
                    for r in fam_rows:
                        r["p_holm"] = round(adj[r.pop("_k")], 4)
                        r["p"] = round(r["p"], 4)
                    rows += fam_rows
    t = pd.DataFrame(rows)
    numbers["egahf"] = results
    _write(t, out_dir, "egahf", "EG-HAF variants minus their neural input (paired over images; 95% grouped bootstrap "
           "interval; two-sided p, Holm over cohorts within model x variant x input x metric). AM-IoU only where "
           "lesion masks exist. anchoring_exact: share of images where the v3 rank-band property holds exactly. "
           "srg_noninferior_0.02: lower 95% bound of the SRG difference above -0.02 (the preregistered margin).")
    return notes


def _best(post: pd.DataFrame, metric: str) -> str:
    return post.groupby("method")[metric].mean().idxmax()


def _e1_rows(s_df, b_df, model_label, n_boot, exclude=frozenset(), tag=""):
    rows, pvals, results = [], {}, {}
    for set_name in [s for s in SETS if s in set(s_df["set"])]:
        s_set = s_df[s_df["set"] == set_name]
        groups = _groups(s_set)
        intr = s_set[s_set.method == "scope"].set_index("image_id")
        comps = [("same SCOPE model", s_set)]
        if b_df is not None and (b_df["set"] == set_name).any():
            comps.append(("black-box twin", b_df[b_df["set"] == set_name]))
        for metric, mlabel in FAITH.items():
            for comp, frame in comps:
                m = frame.method
                post = frame[~m.isin(CONTROLS | INTRINSIC | set(exclude)) & ~m.str.startswith("scope_concept[")]
                post = post.dropna(subset=[metric])
                best = _best(post, metric)
                res = paired(intr[metric], post[post.method == best].set_index("image_id")[metric], groups, n_boot, "sup")
                k = f"{tag}{model_label}/{set_name}/{metric}/{comp}"
                results[k] = {**res, "best": best}
                pvals[k] = res["p"]
                rows.append({"model": model_label, "set": SET_LABELS[set_name], "metric": mlabel,
                             "versus": f"{label(best)} ({comp})", "n": res["n"], "scope": round(res["a"], 4),
                             "posthoc": round(res["b"], 4), "difference": round(res["diff"], 4),
                             "ci95": _fmt_ci(res, 4), "superior": "yes" if res["superior"] else "no", "_k": k})
    adj = holm(pvals) if pvals else {}
    for r in rows:
        r["p_holm"] = round(adj[r.pop("_k")], 4)
    return rows, results


def e1_v2(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    v2, v1, bb = (load(k, inputs, rel, sha256) for k in ("scope-swin-v2", "scope-swin", "bb-swin"))
    if v2 is None:
        return ["e1_v2: no SCOPE-v2 XAI records"]
    rows, results = _e1_rows(v2, bb, "SCOPE-v2 (Swin V2-B)", n_boot)
    _write(pd.DataFrame(rows), out_dir, "e1_v2", "E1 for SCOPE-v2 (secondary): intrinsic map minus the best post-hoc "
           "map on the same model and on the black-box twin (seed 1; superiority; Holm over the family).")
    vrows = []
    for set_name in SETS:
        s2, s1 = v2[v2["set"] == set_name], v1[v1["set"] == set_name]
        groups = pd.concat([_groups(s2), _groups(s1)]).groupby(level=0).first()
        for metric in ("srg_blur_p16", "road_gap", "am_iou"):
            a = s2[s2.method == "scope"].set_index("image_id")[metric]
            b = s1[s1.method == "scope"].set_index("image_id")[metric]
            if a.notna().sum() == 0:
                continue
            res = paired(a, b, groups, n_boot)
            results[f"v2_minus_v1/{set_name}/{metric}"] = res
            vrows.append({"set": SET_LABELS[set_name], "metric": METRICS[metric], "n": res["n"],
                          "scope_v2": round(res["a"], 4), "scope_v1": round(res["b"], 4),
                          "difference": round(res["diff"], 4), "ci95": _fmt_ci(res, 4), "p": round(res["p"], 4)})
    _write(pd.DataFrame(vrows), out_dir, "e1_v2_vs_v1", "SCOPE-v2 minus SCOPE-v1 intrinsic maps (paired images, seed 1; "
           "two-sided; descriptive as declared).")
    numbers["e1_v2"] = results
    return []


def e1_nonpert(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    bb = load("bb-swin", inputs, rel, sha256)
    rows, results = [], {}
    for key in ("scope-swin", "scope-swin-v2"):
        df = load(key, inputs, rel, sha256)
        if df is None:
            continue
        r, res = _e1_rows(df, bb, XAI_RUNS[key][0], n_boot, exclude=PERTURBATION, tag="nonpert/")
        rows += r
        results.update(res)
    numbers["e1_nonpert"] = results
    _write(pd.DataFrame(rows), out_dir, "e1_nonpert", "Exploratory E1: intrinsic map minus the best non-perturbation "
           "post-hoc map (LIME, RISE and Score-CAM removed; they share the metrics' masking mechanism).")
    return []


def e2_maps(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    v1, v2 = load("scope-swin", inputs, rel, sha256), load("scope-swin-v2", inputs, rel, sha256)
    if v1 is None or v2 is None:
        return ["e2_maps: SCOPE records missing"]
    rows, results = [], {}
    concepts = sorted(m for m in set(v1.method) if m.startswith("scope_concept["))
    for set_name in SETS:
        a_set, b_set = v2[v2["set"] == set_name], v1[v1["set"] == set_name]
        groups = pd.concat([_groups(a_set), _groups(b_set)]).groupby(level=0).first()
        for c in concepts:
            a = a_set[a_set.method == c].set_index("image_id").concept_am_iou
            b = b_set[b_set.method == c].set_index("image_id").concept_am_iou
            if a.notna().sum() < 3:
                continue
            res = paired(a, b, groups, n_boot)
            results[f"{set_name}/{c}"] = res
            rows.append({"set": SET_LABELS[set_name], "concept": label(c).split(": ")[1], "n": res["n"],
                         "scope_v2": round(res["a"], 4), "scope_v1": round(res["b"], 4),
                         "difference": round(res["diff"], 4), "ci95": _fmt_ci(res, 4), "p": round(res["p"], 4)})
    numbers["e2_maps"] = results
    _write(pd.DataFrame(rows), out_dir, "e2_maps", "E2 (spatial part): concept-map AM-IoU against ISIC 2018 attribute "
           "masks, SCOPE-v2 minus SCOPE-v1 (paired; seed 1). Joint and post-hoc CBMs have no concept maps.")
    return []


def _ham_groups() -> pd.Series:
    m = pd.read_parquet(ROOT / "data" / "registry" / "manifest.parquet", columns=["dataset", "image_id", "group_id"])
    return m[m.dataset == "ham10000"].drop_duplicates("image_id").set_index("image_id").group_id


def e4(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    rows, results, notes = [], {}, []
    groups = _ham_groups()
    for key, (mlabel, rdir) in SHORTCUTS.items():
        art = key.split("/")[0]
        f = RUNS / rdir / "xai" / f"shortcut_{art}.parquet"
        if not f.exists():
            notes.append(f"e4: missing {rel(f)}")
            continue
        inputs[rel(f)] = sha256(f)
        d = pd.read_parquet(f)
        flip = float(d.drop_duplicates("image_id").flipped.mean())
        ref = d[d.method == E4_REFERENCE].set_index("image_id").energy_on_artifact
        fam, pvals = [], {}
        for method, g in d.groupby("method"):
            g = g.set_index("image_id")
            e_mean, e_lo, e_hi = mean_ci(g.energy_on_artifact, groups, n_boot)
            area = float(g.artifact_area.mean())
            ratio = (g.energy_on_artifact / g.artifact_area)
            r_mean, r_lo, r_hi = mean_ci(ratio, groups, n_boot)
            k = f"{key}/{method}"
            res = paired(g.energy_on_artifact, ref, groups, n_boot) if method != E4_REFERENCE else {}
            if res:
                pvals[k] = res["p"]
            results[k] = {"energy": e_mean, "lo": e_lo, "hi": e_hi, "area": area, "ratio": r_mean, "ratio_lo": r_lo,
                          "ratio_hi": r_hi, "flip_rate": flip, "vs_gradcam": res}
            fam.append({"artifact": art, "model": mlabel, "method": label(method), "n": int(g.index.nunique()),
                        "flip_rate": round(flip, 3), "artifact_area": round(area, 4), "energy": round(e_mean, 4),
                        "energy_ci95": f"[{e_lo:.4f}, {e_hi:.4f}]", "energy_over_area": round(r_mean, 3),
                        "ratio_ci95": f"[{r_lo:.3f}, {r_hi:.3f}]",
                        "vs_gradcam": round(res["diff"], 4) if res else np.nan,
                        "vs_gradcam_ci95": _fmt_ci(res, 4) if res else "", "_k": k})
        adj = holm(pvals) if pvals else {}
        for r in fam:
            k = r.pop("_k")
            r["p_holm"] = round(adj[k], 4) if k in adj else np.nan
        rows += sorted(fam, key=lambda r: -r["energy_over_area"])
    numbers["e4"] = results
    _write(pd.DataFrame(rows), out_dir, "e4", "E4: planted shortcuts (melanoma images carry the artifact in training). "
           "flip_rate: share of test images whose melanoma prediction flips when the artifact is pasted; energy: share "
           "of map mass on the artifact; energy_over_area > 1 means the map favours the artifact over its area. "
           "vs_gradcam: paired difference in energy with Grad-CAM (Holm within each model).")
    return notes


def _map_index(rdir: Path, image_ids: set[str], methods: set[str]) -> dict:
    """(image_id, method) -> 56x56 map from the run's map shards (keys 'b|method', b = order in the shard)."""
    out = {}
    for f in sorted(rdir.glob("main_shard_*.parquet")):
        ids = pd.read_parquet(f, columns=["image_id"]).image_id.drop_duplicates().tolist()
        if not set(ids) & image_ids:
            continue
        z = np.load(f.with_name(f.name.replace("main_shard", "main_maps").replace(".parquet", ".npz")), allow_pickle=True)
        for i, k in enumerate(z["keys"]):
            b, method = str(k).split("|", 1)
            if method in methods and ids[int(b)] in image_ids:
                out[(ids[int(b)], method)] = z[str(i)].astype(np.float32)
    return out


def sanity(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    rows, results, notes = [], {}, []
    for key in ("bb-swin", "scope-swin"):
        f = run_dir(key) / "xai" / "sanity_cascading.parquet"
        if not f.exists():
            notes.append(f"sanity: missing {rel(f)}")
            continue
        inputs[rel(f)] = sha256(f)
        d = pd.read_parquet(f)
        last = d.level.max()
        for method, g in d.groupby("method"):
            lv = g.groupby("level").spearman.mean()
            results[f"cascading/{key}/{method}"] = lv.to_dict()
            rows.append({"test": "cascading", "model": XAI_RUNS[key][0], "method": label(method),
                         "head_only": round(lv.loc[0], 3), "half": round(lv.loc[last // 2], 3),
                         "all_layers": round(lv.loc[last], 3), "n": int(g.image_id.nunique())})
    # label randomisation: the model trained on permuted labels vs the true-label model, same test images
    for key, perm in (("bb-swin", "phase4/labelperm-bb-swin-ham"), ("scope-swin", "phase4/labelperm-scope-swin-ham")):
        pdir, tdir = RUNS / perm / "xai", run_dir(key) / "xai"
        if not any(pdir.glob("main_shard_*.parquet")):
            notes.append(f"sanity: no label-randomisation records for {perm}")
            continue
        p_sel = pd.read_csv(pdir / "selection_main.csv")
        t_sel = pd.read_csv(tdir / "selection_main.csv")
        ids = set(p_sel[p_sel["set"] == "test"].image_id) & set(t_sel[t_sel["set"] == "test"].image_id)
        methods = set(pd.read_parquet(sorted(pdir.glob("main_shard_*.parquet"))[0], columns=["method"]).method)
        methods -= CONTROLS
        pm, tm = _map_index(pdir, ids, methods), _map_index(tdir, ids, methods)
        for f in list(pdir.glob("main_maps_*.npz"))[:1]:
            inputs[rel(f)] = sha256(f)
        for method in sorted(methods):
            rho = [sps.spearmanr(pm[(i, method)].ravel(), tm[(i, method)].ravel())[0] for i in ids
                   if (i, method) in pm and (i, method) in tm]
            rho = np.array([r for r in rho if np.isfinite(r)])
            if len(rho) == 0:
                continue
            results[f"label/{key}/{method}"] = {"mean": float(rho.mean()), "n": int(len(rho))}
            rows.append({"test": "label randomisation", "model": XAI_RUNS[key][0], "method": label(method),
                         "head_only": np.nan, "half": np.nan, "all_layers": round(float(rho.mean()), 3), "n": len(rho)})
    numbers["sanity"] = results
    _write(pd.DataFrame(rows), out_dir, "sanity", "Sanity checks (Adebayo et al.): mean Spearman correlation between the "
           "map of the trained model and the map after cascading parameter randomisation (head only, half of the "
           "backbone, all layers), and of a model retrained on permuted labels. Lower means the map depends on what "
           "the model learned.")
    return notes


def robustness(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    rows, results = [], {}
    for key in ("bb-swin", "scope-swin"):
        f = run_dir(key) / "xai" / "robustness.parquet"
        if not f.exists():
            continue
        inputs[rel(f)] = sha256(f)
        d = pd.read_parquet(f)
        groups = _ham_groups()
        for method, g in d.groupby("method"):
            m, lo, hi = mean_ci(g.set_index("image_id").max_sensitivity, groups, n_boot)
            results[f"{key}/{method}"] = {"mean": m, "lo": lo, "hi": hi}
            rows.append({"model": XAI_RUNS[key][0], "method": label(method), "n": int(g.image_id.nunique()),
                         "max_sensitivity": round(m, 3), "ci95": f"[{lo:.3f}, {hi:.3f}]"})
    numbers["robustness"] = results
    _write(pd.DataFrame(rows).sort_values(["model", "max_sensitivity"]) if rows else pd.DataFrame(), out_dir,
           "robustness", "Max-sensitivity (lower is more stable; HAM10000 test, seed 1).")
    return []


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Critical difference of mean ranks (Demsar 2006): q_alpha from the studentised range / sqrt(2)."""
    q = sps.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def cd_ranks(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    """Blocks: Swin models x cohorts, scored on the expensive subset so every method shares the same images."""
    out_rows, results = [], {}
    for metric in ("srg_blur_p16", "road_gap", "am_iou"):
        blocks = {}
        for key in ("bb-swin", "scope-swin", "scope-swin-v2"):
            df = load(key, inputs, rel, sha256)
            if df is None:
                continue
            df = df[df.expensive & ~df.method.isin(INTRINSIC | {"csm_prior"}) & ~df.method.str.startswith("scope_concept[")]
            for set_name, s in df.groupby("set"):
                means = s.groupby("method")[metric].mean()
                if means.notna().sum() > 0:
                    blocks[f"{key}/{set_name}"] = means
        table = pd.DataFrame(blocks).dropna(axis=0, how="any")  # methods present in every block
        if table.shape[1] < 3:
            continue
        ranks = table.rank(axis=0, ascending=False)  # rank 1 = best
        mean_rank = ranks.mean(axis=1).sort_values()
        stat, p = sps.friedmanchisquare(*[table.loc[m].to_numpy() for m in table.index])
        cd = nemenyi_cd(len(table), table.shape[1])
        results[metric] = {"mean_rank": mean_rank.to_dict(), "friedman_chi2": float(stat), "p": float(p), "cd": cd,
                           "n_blocks": int(table.shape[1]), "k": int(len(table))}
        for m, r in mean_rank.items():
            out_rows.append({"metric": METRICS[metric], "method": label(m), "mean_rank": round(r, 2),
                             "k": len(table), "blocks": table.shape[1], "friedman_p": f"{p:.2e}", "cd": round(cd, 2)})
    numbers["cd_ranks"] = results
    _write(pd.DataFrame(out_rows), out_dir, "cd_ranks", "Mean ranks across cohort x model blocks (Swin black box, "
           "SCOPE-v1, SCOPE-v2; expensive subset, so every method is scored on the same images). Friedman test and "
           "Nemenyi critical difference (alpha 0.05): methods whose mean ranks differ by less than CD are not "
           "distinguishable.")
    return []


def flat_maps(inputs, numbers, out_dir, rel, sha256, n_boot) -> list[str]:
    """Share of explanation maps that are constant over the image (after the method's own rectification): the
    explanation then shows no spatial evidence at all. Counted from the cached 56x56 maps."""
    rows, results = [], {}
    for key in ("scope-swin", "scope-swin-v2", "bcos-vit", "pipnet-convnext", "bb-swin"):
        rdir = run_dir(key) / "xai"
        if not (rdir / "selection_main.csv").exists():
            continue
        sel = pd.read_csv(rdir / "selection_main.csv")
        methods = {"scope", "bcos", "pipnet", "gradcam_post", "integrated_gradients"}
        maps = _map_index(rdir, set(sel.image_id), methods)
        frame = pd.DataFrame([(i, m, float(np.ptp(v)) < 1e-6) for (i, m), v in maps.items()],
                             columns=["image_id", "method", "flat"]).merge(sel[["set", "image_id"]], on="image_id")
        for (method, set_name), g in frame.groupby(["method", "set"]):
            results[f"{key}/{method}/{set_name}"] = {"flat": float(g.flat.mean()), "n": int(len(g))}
            rows.append({"model": XAI_RUNS[key][0], "method": label(method), "set": SET_LABELS[set_name],
                         "n": int(len(g)), "flat_share": round(float(g.flat.mean()), 3)})
    t = pd.DataFrame(rows)
    if not t.empty:
        t = t.pivot_table(index=["model", "method"], columns="set", values="flat_share").reset_index()
        t = t[["model", "method"] + [SET_LABELS[s] for s in SETS if SET_LABELS[s] in t.columns]]
    numbers["flat_maps"] = results
    _write(t, out_dir, "flat_maps", "Share of explanation maps that are constant over the image (no spatial "
           "evidence after rectification), per XAI set (seed 1).")
    return []


SECTIONS = {"xai_leaderboard": xai_leaderboard, "egahf": egahf, "e1_v2": e1_v2, "e1_nonpert": e1_nonpert,
            "e2_maps": e2_maps, "e4": e4, "sanity": sanity, "robustness": robustness, "cd_ranks": cd_ranks,
            "flat_maps": flat_maps}
NEEDS_BOOT = set(SECTIONS) - {"xai_leaderboard"}
