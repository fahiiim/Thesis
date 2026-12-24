"""Fit BCTS on each finished run's calibration split and re-score its other splits (CPU, no GPU hours).

Two scalers per run, both temperature + per-class bias (BCTS), fitted by LBFGS on preds_cal.parquet only:

- ``bcts_bal``: class-balanced NLL (class weights n / (C n_c)). Its argmax is the decision rule of the primary
  balanced-accuracy endpoint (PREREGISTRATION, 2026-12-23). It removes a model's leftover class bias, for
  example SCOPE's lean towards NV, with the same two-parameter-family correction for every model.
- ``bcts``: plain NLL. Probabilities calibrated to the natural class mix, for ECE / NLL reporting.

Raw-logit metrics stay in each run's metrics.json and are reported as secondary.

    python -m scripts.calibrate_runs                       # every finished run under runs/phase*/
    python -m scripts.calibrate_runs runs/phase1/hpo-*     # selected runs
    python -m scripts.calibrate_runs --phase phase2        # one phase (the phase runner's last job)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.common import classification_metrics  # noqa: E402
from src.utils.calibration import BiasCorrectedTemperature, fit_scaler  # noqa: E402

SKIP_PARTS = {"train", "cal"}


def load(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_parquet(path)
    cols = [c for c in frame.columns if c.startswith("logit_")]
    frame = frame[frame.y >= 0]
    return frame[cols].to_numpy(np.float32, copy=True), frame.y.to_numpy(np.int64), [c[len("logit_"):] for c in cols]


def fit(logits: np.ndarray, y: np.ndarray, balanced: bool) -> BiasCorrectedTemperature:
    c = logits.shape[1]
    weight = None
    if balanced:
        counts = np.bincount(y, minlength=c).astype(np.float64)
        weight = np.where(counts > 0, len(y) / (c * np.maximum(counts, 1)), 0.0)
    return fit_scaler(BiasCorrectedTemperature(c), logits, y, class_weight=weight)


def params(scaler: BiasCorrectedTemperature, classes: list[str]) -> dict:
    bias = scaler.bias.detach().numpy()
    return {"temperature": float(scaler.log_t.detach().exp()), "bias": dict(zip(classes, map(float, bias - bias.mean())))}


def calibrate(run: Path, suffix: str = "") -> dict:
    """``suffix`` "_alt": the secondary-rule checkpoint's predictions (preds_<part>_alt.parquet)."""
    z_cal, y_cal, classes = load(run / f"preds_cal{suffix}.parquet")
    scalers = {"bcts_bal": fit(z_cal, y_cal, True), "bcts": fit(z_cal, y_cal, False)}
    out = {"fitted_on": "cal", "n_cal": int(len(y_cal)),
           "scalers": {k: params(s, classes) for k, s in scalers.items()}, "metrics": {}}
    for path in sorted(run.glob(f"preds_*{suffix}.parquet")):
        part = path.stem[len("preds_"):len(path.stem) - len(suffix)]
        if part in SKIP_PARTS or (not suffix and part.endswith("_alt")):
            continue
        z, y, _ = load(path)
        if len(y) == 0:
            continue
        out["metrics"][part] = {"raw": classification_metrics(z, y, classes)}
        for name, s in scalers.items():
            zc = np.log(np.clip(s.probs(z), 1e-12, 1.0))
            out["metrics"][part][name] = classification_metrics(zc, y, classes)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", help="run directories (default: every finished run under runs/phase*/)")
    ap.add_argument("--phase", action="append", default=[], help="calibrate every run of this phase (repeatable)")
    ap.add_argument("--force", action="store_true", help="refit runs that already have calibration.json")
    ap.add_argument("--suffix", default="", help="'_alt': calibrate the secondary-rule checkpoint "
                    "(preds_*_alt.parquet) into calibration_alt.json")
    args = ap.parse_args(argv)
    runs = [Path(r) for r in args.runs] + [r for ph in args.phase for r in sorted((ROOT / "runs" / ph).glob("*"))]
    runs = runs or sorted(ROOT.glob("runs/phase*/*"))
    runs = [r for r in runs if (r / "done.json").exists() and (r / f"preds_cal{args.suffix}.parquet").exists()]
    rows = []
    for run in runs:
        target = run / f"calibration{args.suffix}.json"
        if target.exists() and not args.force:
            res = json.loads(target.read_text())
        else:
            res = calibrate(run, args.suffix)
            target.write_text(json.dumps(res, indent=1))
        for part in ("val", "test"):
            m = res["metrics"].get(part)
            if m:
                rows.append({"run": run.name, "part": part,
                             **{f"bal_acc_{k}": m[k]["balanced_accuracy"] for k in ("raw", "bcts_bal")},
                             **{f"mel_sens_{k}": m[k].get("mel_sensitivity", np.nan) for k in ("raw", "bcts_bal")},
                             "ece_raw": m["raw"]["ece15"], "ece_bcts": m["bcts"]["ece15"]})
    if rows:
        table = pd.DataFrame(rows).pivot(index="run", columns="part")
        table.columns = [f"{a}_{b}" for a, b in table.columns]
        print(table.round(4).to_string())
    print(f"{len(runs)} runs calibrated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
