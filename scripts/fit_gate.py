"""Phase 6: fit the EG-HAF v3 per-class gate on validation images only (nested group-wise CV).

    python -m scripts.fit_gate --run-dir runs/phase2/bb-swin-ham-s1 --neural swin_tcam --n 300

For each validation image and each kappa in the grid, builds the gated map, applies nested rank
anchoring, and records area-matched IoU (expert lesion mask) and blur SRG on the 16 px grid.
Writes ``xai/gate_<neural>.yaml`` with the selected kappa per predicted class and the held-out gain.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.run_xai_suite import load_run, select
from src.data.augment import AugConfig, prepare
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import concept_targets
from src.data.schema import MASK_BIT_LESION
from src.evaluation.rigor import area_matched_iou, patch_flipping
from src.training.common import ROOT, Stopwatch, ledger_append
from src.xai.csm_v2 import ClinicalSaliencyMaskV2
from src.xai.egahf_v3 import DEFAULT_KAPPA_GRID, fit_class_gates, gated_map, nested_rank_anchor
from src.xai.methods import METHODS, as_numpy

DEVICE = torch.device("cuda:0")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--neural", default="swin_tcam")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--srg-margin", type=float, default=0.02)
    p.add_argument("--phase", default="phase6")
    args = p.parse_args(argv)
    cfg, model, data, spec = load_run(args.run_dir)
    rows, parts, classes = data.rows, data.parts, spec.classes
    ct, cw = concept_targets(rows)
    images, masks = open_cache(ROOT / cfg["data"]["cache"])
    loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ct, cw, DEVICE)
    aug = AugConfig(**{**cfg.get("aug", {}), "artifact_prob": 0.0})
    pos = select(rows, parts["val"], args.n, 7)
    csm = ClinicalSaliencyMaskV2()
    gen = torch.Generator(DEVICE).manual_seed(0)
    records = []
    clock, status = Stopwatch(), "interrupted"
    try:
        for start in range(0, len(pos), 8):
            idx = pos[start:start + 8]
            batch = next(loader.iterate(idx, len(idx)))
            x, mbits, _ = prepare(batch.images, batch.masks, False, aug, gen)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                target = model.forward_all(x).logits.float().argmax(1)
            neural = as_numpy(METHODS[args.neural](model, x, target))
            rgb = (torch.nn.functional.interpolate(batch.images.float(), size=x.shape[-2:], mode="bilinear",
                                                   antialias=True).round().clamp(0, 255).byte()
                   .permute(0, 2, 3, 1).cpu().numpy())
            for b in range(len(idx)):
                lesion = ((mbits[b] >> MASK_BIT_LESION) & 1).cpu().numpy()
                if lesion.sum() == 0:
                    continue
                prior = csm.generate(rgb[b]).saliency
                maps = {}
                for k in DEFAULT_KAPPA_GRID:
                    fused, _ = nested_rank_anchor(neural[b], gated_map(neural[b], prior, k))
                    maps[str(k)] = fused
                srg = patch_flipping(model, x[b:b + 1], maps, int(target[b]), patch=16, steps=14, baseline="blur")
                for k in DEFAULT_KAPPA_GRID:
                    records.append({"group_id": int(rows.group_id.iloc[idx[b]]), "cls": classes[int(target[b])],
                                    "kappa": k, "am_iou": area_matched_iou(maps[str(k)], lesion),
                                    "srg": srg[str(k)]["srg"]})
        df = pd.DataFrame(records)
        out_dir = args.run_dir / "xai"
        out_dir.mkdir(exist_ok=True)
        df.to_parquet(out_dir / f"gate_records_{args.neural}.parquet", index=False)
        fit = fit_class_gates(df, args.srg_margin)
        (out_dir / f"gate_{args.neural}.yaml").write_text(yaml.safe_dump(fit, sort_keys=False))
        print(yaml.safe_dump(fit, sort_keys=False))
        status = "done"
    finally:
        ledger_append(f"{args.run_dir.name}:fit_gate", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
