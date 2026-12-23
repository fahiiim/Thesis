"""Residual shares of finished SCOPE runs on the validation split (one inference pass, uncompiled).

Runs trained before 2026-12-23 recorded only the plain residual share; this adds the decision share (class-
centred contributions, see ``SCOPE.decision_residual_share``). Writes <run>/shares.json; the GPU time goes to
the ledger as ``<run>:shares``.

    python -m scripts.scope_shares runs/phase1/hpo-scope-swin-*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.run_xai_suite import DEVICE, load_run
from scripts.train import predict
from src.data.augment import AugConfig
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import concept_targets
from src.training.common import ROOT, Stopwatch, ledger_append


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--phase", default="phase1")
    ap.add_argument("--part", default="val")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args(argv)
    for run in args.runs:
        if not (run / "done.json").exists() or (run / "shares.json").exists():
            continue
        clock, status = Stopwatch(), "failed"
        try:
            cfg, model, data, spec = load_run(run)
            if getattr(model, "kind", "") != "scope":
                status = "skipped"
                continue
            rows = data.rows
            ctarget, cweight = concept_targets(rows)
            images, masks = open_cache(ROOT / cfg["data"]["cache"])
            loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE)
            aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
            pred = predict(model, loader, data.parts[args.part], args.batch, aug)
            res = {"part": args.part, "n": int(len(pred["logits"])),
                   **{f"{k}_mean": float(np.mean(pred[k])) for k in ("residual_share", "decision_residual_share")},
                   **{f"{k}_median": float(np.median(pred[k])) for k in ("residual_share", "decision_residual_share")}}
            (run / "shares.json").write_text(json.dumps(res, indent=1))
            print(run.name, {k: round(v, 3) for k, v in res.items() if k.endswith("_mean")})
            status = "done"
            del model
        finally:
            if status != "skipped":
                ledger_append(f"{run.name}:shares", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
