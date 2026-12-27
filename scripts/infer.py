"""Phase 5: frozen inference on every external cohort + calibration fitted on the ``cal`` split only.

    python -m scripts.infer --run-dir runs/phase2/<job>

Writes preds_<set>.parquet and external_metrics.json into the run directory. No target-cohort
statistics are used (no AdaBN, EM or test-time adaptation): these are frozen, inductive estimates.
Labels outside the model's label space (e.g. SCC for a HAM7 model) are excluded and counted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.run_xai_suite import load_run
from scripts.train import predict, save_predictions
from src.data.augment import AugConfig
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import concept_targets
from src.training.common import ROOT, Stopwatch, classification_metrics, ledger_append, write_json
from src.utils.calibration import BiasCorrectedTemperature, TemperatureScaling, calibration_report, fit_scaler

DEVICE = torch.device("cuda:0")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--phase", default="phase5")
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args(argv)
    cfg, model, data, spec = load_run(args.run_dir)
    rows, parts, classes = data.rows, data.parts, spec.classes
    ctarget, cweight = concept_targets(rows)
    images, masks = open_cache(ROOT / cfg["data"]["cache"])
    loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE)
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    clock, status = Stopwatch(), "interrupted"
    results = {}
    try:
        cal_idx = parts["cal"]
        cal = predict(model, loader, cal_idx, args.batch, aug)
        y_cal = rows.y.to_numpy()[cal_idx]
        scalers = {"temperature": fit_scaler(TemperatureScaling(), cal["logits"], y_cal),
                   "bcts": fit_scaler(BiasCorrectedTemperature(len(classes)), cal["logits"], y_cal)}
        results["calibration_fit_on"] = {"set": "cal", "n": int(len(cal_idx))}
        for name, idx in parts.items():
            if name in ("train", "concept_train"):
                continue
            pred = cal if name == "cal" else predict(model, loader, idx, args.batch, aug)
            # Internal parts (val/cal/test/holdout) were scored once, at the end of training; those predictions stay
            # canonical (PREREGISTRATION: scored once per final model). Only external cohorts are written here.
            if name.startswith("ext_"):
                save_predictions(args.run_dir / f"preds_{name}.parquet", rows, idx, pred, classes)
            y = rows.y.to_numpy()[idx]
            keep = y >= 0
            entry = {"n_total": int(len(y)), "n_excluded_labels": int((~keep).sum()),
                     "excluded_raw_labels": rows.dx_raw.iloc[idx][~keep].astype(str).value_counts().to_dict(),
                     "frozen": classification_metrics(pred["logits"], y, classes)}
            if keep.sum() > 1 and len(np.unique(y[keep])) > 1:
                for sname, scaler in scalers.items():
                    with torch.no_grad():
                        probs = scaler.probs(pred["logits"][keep])
                    entry[f"calibrated_{sname}"] = calibration_report(probs, y[keep])
            results[name] = entry
            print(f"{name}: n={entry['n_total']} bal-acc={entry['frozen'].get('balanced_accuracy', float('nan')):.4f}")
        write_json(args.run_dir / "external_metrics.json", results)
        status = "done"
    finally:
        ledger_append(f"{args.run_dir.name}:infer", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
