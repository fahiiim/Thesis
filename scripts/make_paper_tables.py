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
  e1               ROAD gap and blur SRG (16 px): SCOPE's intrinsic map minus the best post-hoc map, on the same
                   SCOPE model and on the black-box twin, per XAI set (seed 1); superiority; Holm over the family.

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

    def __init__(self, d: Path, inputs: dict, suffix: str = "", part: str = "test"):
        frame = pd.read_parquet(d / f"preds_{part}{suffix}.parquet")
        frame = frame[frame.y >= 0].reset_index(drop=True)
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


def e3(inputs: dict, numbers: dict, out_dir: Path, n_boot: int, suffix: str = "") -> list[str]:
    """``suffix`` "_alt": the secondary checkpoint rule (best validation balanced accuracy; sensitivity only)."""
    rows, notes, pvals, results = [], [], {}, {}
    for protocol in PROTOCOLS:
        for backbone, scope_fam, bb_fam, seeds in E3_PAIRS:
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
                ca, cb = a.bal.argmax(1) == y, b.bal.argmax(1) == y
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
    numbers["e3" + suffix] = {"margin": MARGIN, "n_boot": n_boot, "results": results, "p_holm": adj}
    rule = (" Secondary checkpoint rule (best validation balanced accuracy): sensitivity analysis only."
            if suffix else "")
    write(pd.DataFrame(rows), out_dir / f"e3{suffix}", f"E3{rule}: balanced accuracy, SCOPE minus black box (balanced-BCTS argmax, "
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


def e3_alt(inputs: dict, numbers: dict, out_dir: Path, n_boot: int) -> list[str]:
    return e3(inputs, numbers, out_dir, n_boot, suffix="_alt")


SECTIONS = {"classification": classification, "e3": e3, "e3_alt": e3_alt, "loso": loso, "e1": e1}
NEEDS_BOOT = {"e3", "e3_alt", "loso", "e1"}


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
