"""Paper tables from the per-case files in runs/ (CPU only). Every number in the manuscript's tables comes from here.

Sections (each skipped with a note when its inputs do not exist yet):
  classification   test metrics per model family: balanced accuracy (balanced-BCTS argmax, the primary rule;
                   raw argmax secondary), macro AUROC, melanoma sensitivity, ECE / NLL / Brier after plain BCTS,
                   SCOPE's decision residual share. Mean and SD over seeds.
  e3               SCOPE vs black box, same backbone and seed: paired grouped bootstrap of the balanced-accuracy
                   difference, non-inferiority margin 1.5 points; Swin pooled over seeds 1-3 (mean of the
                   per-seed differences within each draw); Holm across protocols and backbones.
  e3_alt           E3 under the secondary checkpoint rule (best validation balanced accuracy), sensitivity only.
  loso             ISIC 2019 leave-one-source-out: internal test vs held-out source, SCOPE minus black box.
  external         frozen external cohorts (classification, ISIC 2020 melanoma AUROC, strict BCN20000 subset) and
                   DDI malignancy AUROC by Fitzpatrick group (fairness).
  e2_concepts      concept AUROC on Derm7pt test, PH2, DDI (SkinCon colours): SCOPE minus joint CBM, bootstrap, Holm.
  e1               ROAD gap and blur SRG (16 px): SCOPE's intrinsic map minus the best post-hoc map, on the same
                   SCOPE model and on the black-box twin, per XAI set (seed 1); superiority; Holm over the family.
  Phase 7 XAI sections (scripts/xai_tables.py): xai_leaderboard, egahf, e1_v2, e1_nonpert, e2_maps, e4, sanity,
                   robustness, cd_ranks.

Outputs: paper/tables/<section>.{md,csv} and paper/tables/numbers.json (every value, plus the SHA-256 of
every input file).

    python -m scripts.make_paper_tables
    python -m scripts.make_paper_tables --sections e3 --n-boot 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.stats import (N_BOOT, balanced_accuracy, bootstrap_weights, holm, interval,  # noqa: E402
                                  noninferiority, superiority, weighted_mean)
from src.utils.calibration import ece  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import xai_tables  # noqa: E402

RUNS = ROOT / "runs"
PROTOCOLS = {"ham": "phase2", "isic19": "phase3"}
MARGIN = 0.015
# family -> (label, run-name template); {p} protocol, {s} seed
FAMILIES = {
    "bb-swin": ("Black box (Swin V2-B)", "bb-swin-{p}-s{s}"),
    "scope-swin": ("SCOPE (Swin V2-B)", "scope-swin-{p}-s{s}"),
    "scope-swin-nopen": ("SCOPE, no residual penalty (Swin V2-B)", "scope-swin-{p}-nopen-s{s}"),
    "cbm-swin": ("Joint CBM (Swin V2-B)", "cbm-swin-{p}-s{s}"),
    "posthoc-cbm-swin": ("Post-hoc CBM (Swin V2-B)", "posthoc-cbm-swin-{p}"),
    "bb-convnext": ("Black box (ConvNeXt-B)", "bb-convnext-{p}-s{s}"),
    "scope-convnext": ("SCOPE (ConvNeXt-B)", "scope-convnext-{p}-s{s}"),
    "bcos-vit": ("B-cos ViT-B", "bcos-vit-{p}-s{s}"),
    "pipnet-convnext": ("PIP-Net (ConvNeXt-T)", "pipnet-convnext-{p}-s{s}"),
    # v2 (2026-12-27): human concept supervision; runs live in runs/phase2b for both protocols
    "scope-swin-v2": ("SCOPE-v2 (Swin V2-B)", "phase2b/scope-swin-{p}-v2-s{s}"),
    "cbm-swin-v2": ("Joint CBM-v2 (Swin V2-B)", "phase2b/cbm-swin-{p}-v2-s{s}"),
}
E3_PAIRS = [("swin", "scope-swin", "bb-swin", (1, 2, 3)), ("convnext", "scope-convnext", "bb-convnext", (1,))]


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Run:
    """Test predictions of one finished run, with its balanced-BCTS and plain-BCTS scalers applied."""

    def __init__(self, d: Path, inputs: dict, suffix: str = "", part: str = "test", all_rows: bool = False):
        frame = pd.read_parquet(d / f"preds_{part}{suffix}.parquet")
        if not all_rows:  # labels outside the model's label space (y = -1) are excluded from classification metrics
            frame = frame[frame.y >= 0]
        frame = frame.reset_index(drop=True)
        self.dataset = frame["dataset"].to_numpy() if "dataset" in frame else np.full(len(frame), "")
        ccols = [c for c in frame.columns if c.startswith("clogit_")]
        self.concepts, self.clogits = [c[len("clogit_"):] for c in ccols], frame[ccols].to_numpy(np.float64)
        cols = [c for c in frame.columns if c.startswith("logit_")]
        self.name, self.classes = d.name, [c[len("logit_"):] for c in cols]
        self.image_id, self.group, self.y = frame.image_id.to_numpy(), frame.group_id.to_numpy(), frame.y.to_numpy()
        self.raw = frame[cols].to_numpy(np.float64)
        cal = json.loads((d / f"calibration{suffix}.json").read_text())["scalers"]
        self.bal = self._apply(cal["bcts_bal"])
        self.plain = self._apply(cal["bcts"])
        metrics = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        self.dshare = (metrics.get("test") or {}).get("decision_residual_share_mean")
        for f in (f"preds_{part}{suffix}.parquet", f"calibration{suffix}.json"):
            inputs[rel(d / f)] = sha256(d / f)

    def _apply(self, scaler: dict) -> np.ndarray:
        bias = np.array([scaler["bias"][c] for c in self.classes])
        return self.raw / scaler["temperature"] + bias

    def metrics(self) -> dict:
        k = len(self.classes)
        p = softmax(self.plain)
        onehot = np.eye(k)[self.y]
        present = [c for c in range(k) if (self.y == c).any()]
        mel = self.classes.index("mel") if "mel" in self.classes else None
        out = {
            "bal_acc": balanced_accuracy(self.bal.argmax(1) == self.y, self.y, k),
            "bal_acc_raw": balanced_accuracy(self.raw.argmax(1) == self.y, self.y, k),
            # one-vs-rest on softmax probabilities, as in src.training.common.classification_metrics (a raw
            # logit is no ranking score for SCOPE, whose logits share a large class-constant term)
            "macro_auroc": float(np.mean([roc_auc_score(self.y == c, softmax(self.raw)[:, c]) for c in present])),
            "ece": float(ece(p, self.y)),
            "nll": float(-np.log(np.clip(p[np.arange(len(self.y)), self.y], 1e-12, None)).mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean()),
        }
        if mel is not None:
            out["mel_sens"] = float((self.bal.argmax(1)[self.y == mel] == mel).mean())
        if self.dshare is not None:
            out["decision_residual_share"] = float(self.dshare)
        return out


def find_runs(protocol: str, family: str, suffix: str = "") -> dict[int, Path]:
    phase_dir = RUNS / PROTOCOLS[protocol]
    template = FAMILIES[family][1]
    if "/" in template:  # family stored in its own phase directory
        sub, template = template.split("/", 1)
        phase_dir = RUNS / sub
    if "{s}" not in template:
        d = phase_dir / template.format(p=protocol)
        return {1: d} if (d / "calibration.json").exists() else {}
    found = {}
    for s in range(1, 10):
        d = phase_dir / template.format(p=protocol, s=s)
        # The secondary rule only: runs that predate it were re-run into <run>-rerun (2026-12-26); the primary
        # analysis never reads a re-run.
        for cand in (d, d.with_name(d.name + "-rerun")) if suffix else (d,):
            if (cand / f"calibration{suffix}.json").exists() and (cand / f"preds_test{suffix}.parquet").exists():
                found[s] = cand
                break
    return found


def fmt(mean: float, sd: float | None, pct: bool = True) -> str:
    scale = 100 if pct else 1
    if sd is None or np.isnan(sd):
        return f"{mean * scale:.1f}" if pct else f"{mean:.3f}"
    return f"{mean * scale:.1f} ± {sd * scale:.1f}" if pct else f"{mean:.3f} ± {sd:.3f}"


def classification(inputs: dict, numbers: dict, out_dir: Path) -> list[str]:
    rows, notes = [], []
    for protocol in PROTOCOLS:
        for fam, (label, _) in FAMILIES.items():
            runs = find_runs(protocol, fam)
            if not runs:
                continue
            per_seed = {s: Run(d, inputs).metrics() for s, d in runs.items()}
            keys = per_seed[next(iter(per_seed))].keys()
            agg = {k: (float(np.mean([m[k] for m in per_seed.values()])),
                       float(np.std([m[k] for m in per_seed.values()], ddof=1)) if len(per_seed) > 1 else float("nan"))
                   for k in keys}
            numbers.setdefault("classification", {}).setdefault(protocol, {})[fam] = {
                "seeds": sorted(per_seed), "per_seed": per_seed, "mean_sd": agg}
            rows.append({"protocol": protocol, "model": label, "seeds": len(per_seed),
                         "bal_acc": fmt(*agg["bal_acc"]), "bal_acc_raw": fmt(*agg["bal_acc_raw"]),
                         "macro_auroc": fmt(*agg["macro_auroc"], pct=False),
                         "mel_sens": fmt(*agg["mel_sens"]) if "mel_sens" in agg else "",
                         "ece": fmt(*agg["ece"]), "nll": fmt(*agg["nll"], pct=False),
                         "brier": fmt(*agg["brier"], pct=False),
                         "decision_residual_share": fmt(*agg["decision_residual_share"], pct=False)
                         if "decision_residual_share" in agg else ""})
        if not any(r["protocol"] == protocol for r in rows):
            notes.append(f"classification: no finished {protocol} runs yet")
    write(pd.DataFrame(rows), out_dir / "classification", "Test-set classification (balanced accuracy and "
          "melanoma sensitivity: balanced-BCTS argmax, %; ECE %, NLL and Brier after plain BCTS; mean ± SD over seeds)")
    return notes


def e3(inputs: dict, numbers: dict, out_dir: Path, n_boot: int, suffix: str = "", pairs=None, name: str = "e3",
       title: str = "E3", rule: str = "bal") -> list[str]:
    """``suffix`` "_alt": the secondary checkpoint rule (best validation balanced accuracy; sensitivity only).
    ``pairs``/``name``: another comparison family (SCOPE-v2), with its own Holm correction."""
    rows, notes, pvals, results = [], [], {}, {}
    for protocol in PROTOCOLS:
        for backbone, scope_fam, bb_fam, seeds in (pairs or E3_PAIRS):
            s_runs, b_runs = find_runs(protocol, scope_fam, suffix), find_runs(protocol, bb_fam, suffix)
            paired = [s for s in seeds if s in s_runs and s in b_runs]
            if len(paired) < len(seeds):
                notes.append(f"e3{suffix}: {protocol}/{backbone} has seeds {paired} of {list(seeds)}; skipped")
                continue
            loaded = {s: (Run(s_runs[s], inputs, suffix), Run(b_runs[s], inputs, suffix)) for s in paired}
            first_scope, first_bb = loaded[paired[0]]
            for a, b in loaded.values():  # identical test images in identical order: the pairing is exact
                assert (a.image_id == first_scope.image_id).all() and (b.image_id == first_scope.image_id).all()
            y, k = first_scope.y, len(first_scope.classes)
            w = bootstrap_weights(first_scope.group, n_boot, seed=0)
            diffs_boot, diffs = [], []
            for s, (a, b) in loaded.items():
                za, zb = (a.bal, b.bal) if rule == "bal" else (a.raw, b.raw)  # raw argmax: preregistered secondary
                ca, cb = za.argmax(1) == y, zb.argmax(1) == y
                point = balanced_accuracy(ca, y, k) - balanced_accuracy(cb, y, k)
                boot = balanced_accuracy(ca, y, k, w) - balanced_accuracy(cb, y, k, w)
                res = noninferiority(boot, point, MARGIN)
                results[f"{protocol}/{backbone}/s{s}"] = res
                rows.append(row(protocol, backbone, f"seed {s}", res))
                diffs_boot.append(boot)
                diffs.append(point)
            if len(paired) > 1:  # the primary comparison: seeds pooled within each draw
                res = noninferiority(np.mean(diffs_boot, 0), float(np.mean(diffs)), MARGIN)
                results[f"{protocol}/{backbone}/pooled"] = res
                rows.append(row(protocol, backbone, f"pooled ({len(paired)} seeds)", res))
            rows[-1]["primary"] = True  # the pooled row, or the only seed
            pvals[f"{protocol}/{backbone}"] = res["p"]
    adj = holm(pvals) if pvals else {}
    for r in rows:
        r["p_holm"] = f"{adj[r['protocol'] + '/' + r['backbone']]:.4f}" if r.pop("primary", False) else ""
    numbers[name + suffix] = {"margin": MARGIN, "n_boot": n_boot, "results": results, "p_holm": adj}
    caption_rule = (" Secondary checkpoint rule (best validation balanced accuracy): sensitivity analysis only."
                    if suffix else "")
    decision = "balanced-BCTS argmax" if rule == "bal" else "raw argmax"
    write(pd.DataFrame(rows), out_dir / f"{name}{suffix}", f"{title}{caption_rule}: balanced accuracy, SCOPE minus black box ({decision}, "
          "points; 95% grouped paired bootstrap interval; non-inferior if the lower bound > -1.5). Holm over the "
          "primary (pooled or single-seed) comparison of each protocol and backbone.")
    return notes


E1_METRICS = {"road_gap": "ROAD gap", "srg_blur_p16": "SRG (blur, 16 px)"}  # higher = more faithful
CONTROLS = {"center_gaussian", "csm_prior"}  # image priors, not explanations of the model


def load_xai(run_dir: Path, inputs: dict, mode: str = "main") -> pd.DataFrame | None:
    shards = sorted((run_dir / "xai").glob(f"{mode}_shard_*.parquet"))
    for f in shards:
        inputs[rel(f)] = sha256(f)
    return pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True) if shards else None


def posthoc(frame: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc maps only: not the model's intrinsic map, its concept maps, or the image-prior controls."""
    m = frame.method
    return frame[~m.isin(CONTROLS | {"scope", "bcos", "pipnet"}) & ~m.str.startswith("scope_concept[")]


def e1(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    """SCOPE's intrinsic map vs the best post-hoc map (highest mean on that set) on the same SCOPE model and
    on the black-box twin (same backbone, seed 1; images paired by id). Superiority: lower 95% bound > 0."""
    rows, notes, pvals, results = [], [], {}, {}
    for protocol in PROTOCOLS:
        for backbone, scope_fam, bb_fam, _ in E3_PAIRS:
            s_run, b_run = find_runs(protocol, scope_fam).get(1), find_runs(protocol, bb_fam).get(1)
            s_df = load_xai(s_run, inputs) if s_run else None
            b_df = load_xai(b_run, inputs) if b_run else None
            if s_df is None:
                notes.append(f"e1: no XAI records for {protocol}/{backbone} SCOPE seed 1")
                continue
            for set_name in sorted(s_df["set"].unique()):
                s_set = s_df[s_df["set"] == set_name]
                groups = s_set.drop_duplicates("image_id").set_index("image_id").group_id
                intrinsic = s_set[s_set.method == "scope"].set_index("image_id")
                comparisons = [("same SCOPE model", s_set)]
                if b_df is not None and (b_df["set"] == set_name).any():
                    comparisons.append(("black-box twin", b_df[b_df["set"] == set_name]))
                for metric, label in E1_METRICS.items():
                    if metric not in s_set:
                        continue
                    for comp, frame in comparisons:
                        post = posthoc(frame).dropna(subset=[metric])
                        if post.empty:
                            continue
                        best = post.groupby("method")[metric].mean().idxmax()
                        other = post[post.method == best].set_index("image_id")[metric]
                        diff = (intrinsic[metric] - other).dropna()
                        if diff.empty:
                            continue
                        w = bootstrap_weights(groups.loc[diff.index].to_numpy(), n_boot, seed=0)
                        res = superiority(weighted_mean(diff.to_numpy(), w), float(diff.mean()))
                        key = f"{protocol}/{backbone}/{set_name}/{metric}/{comp}"
                        results[key] = {**res, "best_posthoc": best, "n_images": int(len(diff))}
                        pvals[key] = res["p"]
                        rows.append({"protocol": protocol, "backbone": backbone, "set": set_name, "metric": label,
                                     "versus": f"{best} ({comp})", "n": len(diff),
                                     "scope": f"{intrinsic[metric].loc[diff.index].mean():.4f}",
                                     "posthoc": f"{other.loc[diff.index].mean():.4f}",
                                     "difference": f"{res['diff']:+.4f}", "ci95": f"[{res['lo']:+.4f}, {res['hi']:+.4f}]",
                                     "superior": "yes" if res["superior"] else "no", "_key": key})
    adj = holm(pvals) if pvals else {}
    for r in rows:
        r["p_holm"] = f"{adj[r.pop('_key')]:.4f}"
    numbers["e1"] = {"n_boot": n_boot, "results": results, "p_holm": adj}
    write(pd.DataFrame(rows), out_dir / "e1", "E1: faithfulness of SCOPE's intrinsic map minus the best post-hoc map "
          "(seed 1; 95% grouped paired bootstrap interval; superior if the lower bound > 0; Holm over the family).")
    return notes


def row(protocol, backbone, comparison, res) -> dict:
    return {"protocol": protocol, "backbone": backbone, "comparison": comparison,
            "difference": f"{100 * res['diff']:+.2f}", "ci95": f"[{100 * res['lo']:+.2f}, {100 * res['hi']:+.2f}]",
            "p_one_sided": f"{res['p']:.4f}", "noninferior": "yes" if res["noninferior"] else "no"}


def write(frame: pd.DataFrame, stem: Path, caption: str) -> None:
    if frame.empty:
        return
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(f"{caption}\n\n{frame.to_markdown(index=False)}\n")


LOSO_SOURCES = ("ham", "bcn", "msk")


def loso(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    """ISIC 2019 leave-one-source-out (Swin, seed 1): balanced accuracy (balanced BCTS) on the internal test
    split and on the held-out source; SCOPE minus black box on the held-out source with a paired grouped
    bootstrap interval (descriptive; not a preregistered endpoint)."""
    rows, notes, results = [], [], {}
    for src in LOSO_SOURCES:
        runs = {m: RUNS / "phase3" / f"{m}-swin-isic19-loso-{src}" for m in ("bb", "scope")}
        if not all((d / "calibration.json").exists() and (d / f"preds_holdout_{src}.parquet").exists()
                   for d in runs.values()):
            notes.append(f"loso: {src} not finished")
            continue
        test = {m: Run(d, inputs) for m, d in runs.items()}
        held = {m: Run(d, inputs, part=f"holdout_{src}") for m, d in runs.items()}
        assert (held["bb"].image_id == held["scope"].image_id).all()
        k = len(held["bb"].classes)
        acc = {(m, where): balanced_accuracy(r.bal.argmax(1) == r.y, r.y, k)
               for where, runs_ in (("test", test), ("held-out", held)) for m, r in runs_.items()}
        y = held["bb"].y
        w = bootstrap_weights(held["bb"].group, n_boot, seed=0)
        cs, cb = held["scope"].bal.argmax(1) == y, held["bb"].bal.argmax(1) == y
        boot = balanced_accuracy(cs, y, k, w) - balanced_accuracy(cb, y, k, w)
        lo, hi = interval(boot)
        diff = acc[("scope", "held-out")] - acc[("bb", "held-out")]
        results[src] = {"acc": {f"{m}/{where}": v for (m, where), v in acc.items()},
                        "scope_minus_bb_heldout": {"diff": diff, "lo": lo, "hi": hi}, "n_heldout": int(len(y))}
        for m, label in (("bb", "Black box"), ("scope", "SCOPE")):
            rows.append({"source left out": src, "model": label, "internal test": f"{100 * acc[(m, 'test')]:.1f}",
                         "on held-out source": f"{100 * acc[(m, 'held-out')]:.1f}",
                         "drop": f"{100 * (acc[(m, 'held-out')] - acc[(m, 'test')]):+.1f}",
                         "SCOPE - black box (held-out)": f"{100 * diff:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
                         if m == "scope" else ""})
    numbers["loso"] = {"n_boot": n_boot, "results": results}
    write(pd.DataFrame(rows), out_dir / "loso", "ISIC 2019 leave-one-source-out (Swin V2-B, seed 1): balanced accuracy "
          "(balanced-BCTS argmax, %) on the internal test split and on the source left out of training; "
          "95% grouped paired bootstrap interval for SCOPE minus black box on the held-out source.")
    return notes


MANIFEST = ROOT / "data" / "registry" / "manifest.parquet"
EXT_COHORTS = {"ham": ["ext_isic2019_bcn", "ext_isic2019_msk", "ext_bcn20000", "ext_isic2020", "ext_ph2", "ext_derm7pt",
                       "ext_ddi"],
               "isic19": ["ext_bcn20000", "ext_isic2020", "ext_ph2", "ext_derm7pt", "ext_ddi"]}
MALIGNANT = ("mel", "bcc", "akiec", "scc")
_MANIFEST: dict = {}


def manifest() -> pd.DataFrame:
    if not _MANIFEST:
        cols = ["dataset", "image_id", "group_id", "mel_binary", "fitzpatrick"]
        m = pd.read_parquet(MANIFEST)
        _MANIFEST["m"] = m[cols + [c for c in m.columns if c.startswith("c_")]].set_index(["dataset", "image_id"])
    return _MANIFEST["m"]


def meta_for(run: "Run", column: str) -> np.ndarray:
    keys = pd.MultiIndex.from_arrays([run.dataset, run.image_id])
    return manifest()[column].reindex(keys).to_numpy()


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    ok = ~pd.isna(labels)
    labels = labels[ok].astype(int)
    return float(roc_auc_score(labels, scores[ok])) if 0 < labels.sum() < len(labels) else float("nan")


def weighted_auroc(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC per bootstrap draw (rows of ``weights``): Mann-Whitney with image weights, ties counted one half."""
    order = np.argsort(scores, kind="stable")
    s, y, w = scores[order], labels[order].astype(bool), np.atleast_2d(weights)[:, order].astype(np.float64)
    neg = np.where(~y, w, 0.0)
    below = np.cumsum(neg, axis=1) - neg  # negative weight strictly before each position (score order)
    out = np.empty(len(w))
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    tie_neg = np.zeros_like(w)  # negative weight sharing the score of each position
    for a, c in zip(start, counts):
        if c > 1:
            tie_neg[:, a:a + c] = neg[:, a:a + c].sum(1, keepdims=True)
            below[:, a:a + c] = below[:, a:a + 1]
    num = (np.where(y, w, 0.0) * (below + 0.5 * tie_neg)).sum(1)
    den = np.where(y, w, 0.0).sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return out


def external(inputs: dict, numbers: dict, out_dir: Path) -> list[str]:
    """Frozen external cohorts: balanced accuracy (balanced-BCTS argmax) on labels inside the model's label space,
    macro AUROC, melanoma sensitivity; ISIC 2020 melanoma-vs-rest AUROC over every image; for ISIC 2019 models a
    strict BCN20000 subset without any ISIC 2019 image; DDI malignancy AUROC by Fitzpatrick group (fairness)."""
    rows, fair, notes, results = [], [], [], {}
    for protocol, cohorts in EXT_COHORTS.items():
        isic19_groups = None
        for fam, (label, _) in FAMILIES.items():
            runs = find_runs(protocol, fam)
            for cohort in cohorts:
                have = {s: d for s, d in runs.items() if (d / f"preds_{cohort}.parquet").exists()}
                if not have:
                    continue
                variants = [(cohort, None)]
                if protocol == "isic19" and cohort == "ext_bcn20000":
                    if isic19_groups is None:
                        m = manifest().reset_index()
                        isic19_groups = set(m.loc[m.dataset == "isic2019", "group_id"])
                    variants.append((cohort + " (strict)", isic19_groups))
                for name, drop_groups in variants:
                    per_seed = {}
                    for s, d in have.items():
                        r = Run(d, inputs, part=cohort, all_rows=True)
                        keep = np.ones(len(r.y), bool) if drop_groups is None else ~np.isin(r.group, list(drop_groups))
                        lab = keep & (r.y >= 0)
                        k = len(r.classes)
                        res = {"n_total": int(keep.sum()), "n_labelled": int(lab.sum())}
                        if lab.sum() and len(np.unique(r.y[lab])) > 1:
                            res["bal_acc"] = balanced_accuracy(r.bal.argmax(1)[lab] == r.y[lab], r.y[lab], k)
                            res["bal_acc_raw"] = balanced_accuracy(r.raw.argmax(1)[lab] == r.y[lab], r.y[lab], k)
                            p = softmax(r.raw[lab])
                            present = [c for c in range(k) if 0 < (r.y[lab] == c).sum() < lab.sum()]
                            res["macro_auroc"] = float(np.mean([roc_auc_score(r.y[lab] == c, p[:, c]) for c in present]))
                            if "mel" in r.classes and (r.y[lab] == r.classes.index("mel")).any():
                                mi = r.classes.index("mel")
                                res["mel_sens"] = float((r.bal.argmax(1)[lab][r.y[lab] == mi] == mi).mean())
                        p_all = softmax(r.raw)
                        if cohort == "ext_isic2020" and "mel" in r.classes:
                            res["mel_auroc_all"] = auroc(p_all[keep, r.classes.index("mel")], meta_for(r, "mel_binary")[keep])
                        if cohort == "ext_ddi":
                            mal = [r.classes.index(c) for c in MALIGNANT if c in r.classes]
                            p_mal, y_mal, fitz = p_all[:, mal].sum(1), meta_for(r, "mel_binary"), meta_for(r, "fitzpatrick")
                            res["malignancy_auroc"] = auroc(p_mal, y_mal)
                            for g in sorted(pd.unique(fitz[~pd.isna(fitz)])):
                                res[f"malignancy_auroc_fst{int(g)}"] = auroc(p_mal[fitz == g], y_mal[fitz == g])
                        per_seed[s] = res
                    keys = sorted({k for v in per_seed.values() for k in v if k not in ("n_total", "n_labelled")})
                    agg = {k: (float(np.nanmean([v.get(k, np.nan) for v in per_seed.values()])),
                               float(np.nanstd([v.get(k, np.nan) for v in per_seed.values()], ddof=1))
                               if len(per_seed) > 1 else float("nan")) for k in keys}
                    results.setdefault(protocol, {}).setdefault(name, {})[fam] = {"per_seed": per_seed, "mean_sd": agg}
                    first = next(iter(per_seed.values()))
                    row = {"protocol": protocol, "cohort": name, "model": label, "seeds": len(per_seed),
                           "n_labelled": first["n_labelled"]}
                    for k, pct in (("bal_acc", True), ("bal_acc_raw", True), ("macro_auroc", False), ("mel_sens", True),
                                   ("mel_auroc_all", False), ("malignancy_auroc", False)):
                        row[k] = fmt(*agg[k], pct=pct) if k in agg else ""
                    rows.append(row)
                    if cohort == "ext_ddi":
                        fair.append({"protocol": protocol, "model": label, "seeds": len(per_seed),
                                     **{k.replace("malignancy_auroc", "auroc"): fmt(*v, pct=False)
                                        for k, v in agg.items() if k.startswith("malignancy_auroc")}})
    if not rows:
        notes.append("external: no external predictions yet (Phase 5)")
    numbers["external"] = results
    write(pd.DataFrame(rows), out_dir / "external", "Frozen external cohorts (no adaptation). Balanced accuracy and "
          "melanoma sensitivity: balanced-BCTS argmax on labels inside the model's label space (%); macro AUROC on "
          "softmax; ISIC 2020: melanoma-vs-rest AUROC over every image; mean ± SD over seeds.")
    write(pd.DataFrame(fair), out_dir / "fairness", "DDI malignancy AUROC (sum of malignant-class probabilities) "
          "overall and by Fitzpatrick group (fst12 = I–II, fst34 = III–IV, fst56 = V–VI); mean ± SD over seeds.")
    return notes


E2_COHORTS = ("ext_derm7pt", "ext_ph2", "ext_ddi")
E2_MIN_POS = 5  # a concept enters a cohort's mean AUROC only with >= 5 positive and >= 5 negative images


def concept_cols(run: "Run", cohort_runs: list["Run"]) -> list[str]:
    """Concepts with enough human labels in this cohort (same set for every compared run)."""
    labels = {c: meta_for(run, f"c_{c}") for c in run.concepts}
    return [c for c, v in labels.items() if np.nansum(v == 1) >= E2_MIN_POS and np.nansum(v == 0) >= E2_MIN_POS]


def mean_concept_auroc(run: "Run", concepts: list[str], weights: np.ndarray | None = None):
    vals = []
    for c in concepts:
        y = meta_for(run, f"c_{c}")
        ok = ~pd.isna(y)
        score = run.clogits[ok, run.concepts.index(c)]
        if weights is None:
            vals.append(auroc(score, y[ok]))
        else:
            vals.append(weighted_auroc(score, y[ok].astype(int), weights[:, ok]))
    return float(np.nanmean(vals)) if weights is None else np.nanmean(np.stack(vals), axis=0)


def e2_concepts(inputs: dict, numbers: dict, out_dir: Path, n_boot: int, scope_fam: str = "scope-swin",
                comparators=(("joint CBM", "cbm-swin"), ("post-hoc CBM", "posthoc-cbm-swin")),
                name: str = "e2_concepts", title: str = "E2, concept AUROC") -> list[str]:
    """E2 (concept AUROC part): mean AUROC of the concept logits against human concept labels on Derm7pt test, PH2
    and DDI (SkinCon colours); SCOPE minus each comparator (joint CBM; post-hoc CBM, seed 1 only), paired grouped
    bootstrap over the seeds both have (seeds pooled within each draw); Holm over protocols x cohorts x comparators."""
    rows, notes, pvals, results = [], [], {}, {}
    for protocol in PROTOCOLS:
        for cohort in E2_COHORTS:
            scope = {s: d for s, d in find_runs(protocol, scope_fam).items() if (d / f"preds_{cohort}.parquet").exists()}
            if not scope:
                notes.append(f"{name}: no {cohort} predictions for {protocol} {scope_fam}")
                continue
            s_runs = {s: Run(d, inputs, part=cohort, all_rows=True) for s, d in scope.items()}
            first = next(iter(s_runs.values()))
            concepts = concept_cols(first, [])
            if not concepts:
                notes.append(f"{name}: {protocol}/{cohort} has no concept with >= {E2_MIN_POS} positives and negatives")
                continue
            point_s = {s: mean_concept_auroc(r, concepts) for s, r in s_runs.items()}
            w = bootstrap_weights(first.group, n_boot, seed=0)
            boot_s = {s: mean_concept_auroc(r, concepts, w) for s, r in s_runs.items()}
            for comp_label, comp_fam in comparators:
                comp = {s: d for s, d in find_runs(protocol, comp_fam).items() if (d / f"preds_{cohort}.parquet").exists()}
                c_runs = {s: Run(d, inputs, part=cohort, all_rows=True) for s, d in comp.items()}
                for r in c_runs.values():  # identical images in identical order: the pairing is exact
                    assert (r.image_id == first.image_id).all()
                point_c = {s: mean_concept_auroc(r, concepts) for s, r in c_runs.items()}
                row = {"protocol": protocol, "cohort": cohort, "versus": comp_label, "concepts": len(concepts),
                       "n_images": len(first.y),
                       "scope": fmt(np.mean(list(point_s.values())), np.std(list(point_s.values()), ddof=1)
                                    if len(point_s) > 1 else None, pct=False),
                       "comparator": fmt(np.mean(list(point_c.values())), np.std(list(point_c.values()), ddof=1)
                                         if len(point_c) > 1 else None, pct=False) if point_c else "(missing)"}
                paired = [s for s in point_s if s in point_c]
                if paired:
                    boot = np.mean([boot_s[s] - mean_concept_auroc(c_runs[s], concepts, w) for s in paired], axis=0)
                    res = superiority(boot, float(np.mean([point_s[s] - point_c[s] for s in paired])))
                    key = f"{protocol}/{cohort}/{comp_label}"
                    results[key] = {**res, "concepts": concepts, "seeds": paired}
                    pvals[key] = res["p"]
                    row.update({"seeds_paired": len(paired), "difference": f"{res['diff']:+.4f}",
                                "ci95": f"[{res['lo']:+.4f}, {res['hi']:+.4f}]",
                                "superior": "yes" if res["superior"] else "no", "_key": key})
                else:
                    notes.append(f"{name}: no {comp_label} predictions on {protocol}/{cohort}")
                rows.append(row)
    adj = holm(pvals) if pvals else {}
    for r in rows:
        key = r.pop("_key", None)
        r["p_holm"] = f"{adj[key]:.4f}" if key else ""
    numbers[name] = {"n_boot": n_boot, "min_pos": E2_MIN_POS, "results": results, "p_holm": adj}
    write(pd.DataFrame(rows), out_dir / name, f"{title}: mean AUROC of concept logits against human "
          "concept labels (concepts with >= 5 positive and >= 5 negative images); SCOPE minus comparator, 95% grouped "
          "paired bootstrap interval (Swin V2-B, seeds pooled over the seeds both models have); Holm over the family.")
    return notes


def e3_alt(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e3(inputs, numbers, out_dir, n_boot, suffix="_alt")


def e3_v2(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e3(inputs, numbers, out_dir, n_boot, pairs=[("swin", "scope-swin-v2", "bb-swin", (1, 2, 3))], name="e3_v2",
              title="E3 for SCOPE-v2 (secondary, declared 2026-12-27)")


def e3_raw(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e3(inputs, numbers, out_dir, n_boot, name="e3_raw", title="E3, raw argmax (preregistered secondary)", rule="raw")


def e3_v2_raw(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e3(inputs, numbers, out_dir, n_boot, pairs=[("swin", "scope-swin-v2", "bb-swin", (1, 2, 3))], name="e3_v2_raw",
              title="E3 for SCOPE-v2, raw argmax (secondary)", rule="raw")


def e2_concepts_v2(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e2_concepts(inputs, numbers, out_dir, n_boot, scope_fam="scope-swin-v2",
                       comparators=(("joint CBM-v2", "cbm-swin-v2"), ("SCOPE-v1", "scope-swin")),
                       name="e2_concepts_v2", title="E2 for SCOPE-v2 (secondary, declared 2026-12-27)")


SECTIONS = {"classification": classification, "e3": e3, "e3_raw": e3_raw, "e3_alt": e3_alt, "e3_v2": e3_v2,
            "e3_v2_raw": e3_v2_raw, "loso": loso,
            "external": external, "e2_concepts": e2_concepts, "e2_concepts_v2": e2_concepts_v2, "e1": e1}
NEEDS_BOOT = {"e3", "e3_raw", "e3_alt", "e3_v2", "e3_v2_raw", "loso", "e2_concepts", "e2_concepts_v2", "e1"}


ABLATIONS = {  # (label, reference run template, ablation run template, seeds); {s} = seed
    "v2": [("no residual channel", "phase2b/scope-swin-ham-v2-s{s}", "phase2b/abl-scope-swin-ham-v2-no-residual-s{s}"),
           ("no pixel-level concept masks", "phase2b/scope-swin-ham-v2-s{s}", "phase2b/abl-scope-swin-ham-v2-no-pixel-s{s}")],
    "v1": [("no prior alignment", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-no-align"),
           ("no artifact counterfactuals", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-no-artifact"),
           ("no pixel-level concept masks", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-no-pixel"),
           ("no MONET pseudo-labels", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-no-pseudo"),
           ("no residual channel", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-no-residual"),
           ("signed head (W unconstrained)", "phase2/scope-swin-ham-s{s}", "phase4/abl-scope-swin-ham-signed-head"),
           ("black box + artifact augmentation", "phase2/bb-swin-ham-s{s}", "phase4/abl-bb-swin-ham-artifact-aug")],
}


def ablations(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    """SCOPE ablations on HAM10000 (balanced-BCTS argmax): SCOPE-v2 with three seeds (the ablation evidence, seeds
    pooled within each bootstrap draw) and the one-seed v1 ablations (exploratory). Ablation minus its reference."""
    rows, results, notes = [], {}, []
    for version, items in ABLATIONS.items():
        seeds = (1, 2, 3) if version == "v2" else (1,)
        for label, ref_t, abl_t in items:
            pairs = [(RUNS / ref_t.format(s=s), RUNS / abl_t.format(s=s)) for s in seeds]
            if not all((a / "calibration.json").exists() and (b / "calibration.json").exists() for a, b in pairs):
                notes.append(f"ablations: missing runs for {version}/{label}")
                continue
            loaded = [(Run(a, inputs), Run(b, inputs)) for a, b in pairs]
            first = loaded[0][0]
            for a, b in loaded:
                assert (a.image_id == first.image_id).all() and (b.image_id == first.image_id).all()
            y, k = first.y, len(first.classes)
            w = bootstrap_weights(first.group, n_boot, seed=0)
            boots, points = [], []
            for a, b in loaded:
                ca, cb = b.bal.argmax(1) == y, a.bal.argmax(1) == y  # ablation, reference
                points.append(balanced_accuracy(ca, y, k) - balanced_accuracy(cb, y, k))
                boots.append(balanced_accuracy(ca, y, k, w) - balanced_accuracy(cb, y, k, w))
            boot, point = np.mean(boots, 0), float(np.mean(points))
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            m_ref = [a.metrics() for a, _ in loaded]
            m_abl = [b.metrics() for _, b in loaded]

            def agg(ms, key, pct=True):
                vals = [m[key] for m in ms if key in m]
                if not vals:
                    return ""
                return fmt(float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None, pct=pct)
            key = f"{version}/{label}"
            results[key] = {"diff": point, "lo": float(lo), "hi": float(hi), "seeds": list(seeds),
                            "reference": [m["bal_acc"] for m in m_ref], "ablation": [m["bal_acc"] for m in m_abl],
                            "residual_share": [m.get("decision_residual_share") for m in m_abl]}
            rows.append({"version": "SCOPE-v2 (3 seeds)" if version == "v2" else "SCOPE-v1 (seed 1, exploratory)",
                         "ablation": label, "bal_acc_reference": agg(m_ref, "bal_acc"),
                         "bal_acc_ablation": agg(m_abl, "bal_acc"), "difference": f"{point * 100:+.2f}",
                         "ci95": f"[{lo * 100:+.2f}, {hi * 100:+.2f}]",
                         "macro_auroc": agg(m_abl, "macro_auroc", pct=False), "mel_sens": agg(m_abl, "mel_sens"),
                         "ece": agg(m_abl, "ece"),
                         "residual_share": agg(m_abl, "decision_residual_share", pct=False)})
    numbers["ablations"] = results
    write(pd.DataFrame(rows), out_dir / "ablations", "SCOPE ablations, HAM10000 test (balanced-BCTS argmax, %): "
          "ablation minus its reference model (full SCOPE, or the black box for the artifact-augmentation row); 95% "
          "grouped paired bootstrap interval, seeds pooled within each draw. residual_share: mean share of the "
          "decision carried by the residual channel.")
    return notes


SECTIONS["ablations"] = ablations
NEEDS_BOOT.add("ablations")


def _xai_section(fn, boot: bool):
    """Phase 7 XAI sections live in scripts/xai_tables.py; they also need the input-hash helpers."""
    if boot:
        return lambda inputs, numbers, out, n_boot: fn(inputs, numbers, out, rel, sha256, n_boot)
    return lambda inputs, numbers, out: fn(inputs, numbers, out, rel, sha256)


SECTIONS.update({k: _xai_section(f, k in xai_tables.NEEDS_BOOT) for k, f in xai_tables.SECTIONS.items()})
NEEDS_BOOT |= xai_tables.NEEDS_BOOT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=list(SECTIONS))
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "tables")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    inputs, numbers, notes = {}, {}, []
    for name in args.sections:
        fn = SECTIONS[name]
        notes += fn(inputs, numbers, args.out, args.n_boot) if name in NEEDS_BOOT else fn(inputs, numbers, args.out)
    target = args.out / "numbers.json"
    if set(args.sections) != set(SECTIONS) and target.exists():  # a partial run updates its sections only
        old = json.loads(target.read_text())
        inputs = {**old.get("inputs_sha256", {}), **inputs}
        numbers = {**{k: v for k, v in old.items() if k not in ("inputs_sha256", "notes")}, **numbers}
    numbers["inputs_sha256"] = dict(sorted(inputs.items()))
    numbers["notes"] = notes
    target.write_text(json.dumps(numbers, indent=1, default=float))
    for n in notes:
        print("note:", n)
    print(f"wrote {sorted(p.name for p in args.out.iterdir())} to {rel(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
