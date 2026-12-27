"""Frozen external scoring of a fitted post-hoc CBM (concept scores + class logits), for E2.

    python -m scripts.posthoc_cbm_external --run-dir runs/phase2/posthoc-cbm-swin-ham

Uses the run's saved concept bank and classifier (pcbm.npz: CAVs, bias, active concepts, scaler, sparse logistic
weights) on the black box's pooled features of every external cohort. Nothing is refitted; internal parts keep the
predictions written by scripts/posthoc_cbm.py. Writes preds_ext_*.parquet and external_metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.posthoc_cbm import concept_scores, embed
from scripts.run_xai_suite import DEVICE, load_run
from scripts.train import save_predictions
from src.data.augment import AugConfig
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import concept_targets
from src.training.common import ROOT, Stopwatch, classification_metrics, ledger_append, write_json


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--phase", default="phase5")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args(argv)
    done = json.loads((args.run_dir / "done.json").read_text())
    bank = np.load(args.run_dir / "pcbm.npz")
    clock, status = Stopwatch(), "interrupted"
    try:
        cfg, model, data, spec = load_run(Path(done["blackbox_run"]))
        rows, parts, classes = data.rows, data.parts, spec.classes
        ctarget, cweight = concept_targets(rows)
        images, masks = open_cache(ROOT / cfg["data"]["cache"])
        loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE)
        aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
        active = bank["active"]
        # Check: the saved bank must reproduce the internal test logits written by scripts/posthoc_cbm.py
        import pandas as pd
        saved = pd.read_parquet(args.run_dir / "preds_test.parquet")
        f_test = embed(model, loader, parts["test"], args.batch_size, aug)
        z_test = (concept_scores(f_test, bank["cavs"], bank["bias"])[:, active] - bank["scaler_mean"]) / bank["scaler_scale"]
        recomputed = z_test @ bank["coef"].T + bank["intercept"]
        cols = [f"logit_{c}" for c in classes]
        diff = float(np.abs(recomputed - saved[cols].to_numpy()).max())
        agree = float((recomputed.argmax(1) == saved[cols].to_numpy().argmax(1)).mean())
        print(f"check vs saved test logits: max |diff| {diff:.4f}, argmax agreement {agree:.4f}")
        results = {"check_test": {"max_abs_logit_diff": diff, "argmax_agreement": agree}}
        for name, idx in parts.items():
            if not name.startswith("ext_") or not len(idx):
                continue
            feats = embed(model, loader, idx, args.batch_size, aug)
            scores = concept_scores(feats, bank["cavs"], bank["bias"])
            z = (scores[:, active] - bank["scaler_mean"]) / bank["scaler_scale"]
            logits = z @ bank["coef"].T + bank["intercept"]
            save_predictions(args.run_dir / f"preds_{name}.parquet", rows, idx,
                             {"logits": logits, "concept_logits": scores}, classes)
            y = rows.y.to_numpy()[idx]
            results[name] = {"n_total": int(len(y)), "n_excluded_labels": int((y < 0).sum()),
                             "frozen": classification_metrics(logits, y, classes)}
            print(f"{name}: n={len(y)} bal-acc={results[name]['frozen'].get('balanced_accuracy', float('nan')):.4f}")
        write_json(args.run_dir / "external_metrics.json", results)
        status = "done"
        del model
        torch.cuda.empty_cache()
    finally:
        ledger_append(f"{args.run_dir.name}:infer", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
