"""Phase 1 (CPU): CSM-v2 lesion segmentation for every cached image -> mask bit 6 + quality column.

    python -m scripts.build_prior_masks --registry data/registry --cache data/cache

Only images without a ground-truth lesion mask need it for SCOPE's alignment loss, but all
images are processed so the prior can also be compared with expert masks (gate check).
Resumable: finished cache indices are recorded in ``prior_quality.csv``.
"""

from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy loads: 1 thread/process
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cache import open_cache
from src.data.registry import load_manifest, save_manifest
from src.data.schema import MASK_BIT_LESION, MASK_BIT_PRIOR

_STATE: dict = {}


def _init(cache_dir: str) -> None:
    import cv2

    cv2.setNumThreads(1)  # one thread per worker process: N processes x M threads oversubscribes the CPU
    from src.xai.csm_v2 import ClinicalSaliencyMaskV2

    _STATE["images"], _STATE["masks"] = open_cache(Path(cache_dir), mode="r+")
    _STATE["csm"] = ClinicalSaliencyMaskV2()


def _one(idx: int) -> tuple[int, float, float]:
    rgb = np.asarray(_STATE["images"][idx])
    res = _STATE["csm"].generate(rgb)
    prior = (res.lesion_mask > 0).astype(np.uint8)
    bits = _STATE["masks"][idx]
    gt = (bits >> MASK_BIT_LESION) & 1
    iou = float((gt & prior).sum() / max((gt | prior).sum(), 1)) if gt.any() else float("nan")
    _STATE["masks"][idx] = (bits & ~np.uint8(1 << MASK_BIT_PRIOR)) | (prior << MASK_BIT_PRIOR)
    return idx, float(res.quality), iou


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("data/registry"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args(argv)
    manifest = load_manifest(args.registry)
    out = args.cache / "prior_quality.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["cache_idx", "prior_q", "prior_iou_vs_gt"])
    todo = sorted(set(manifest.cache_idx.dropna().astype(int)) - set(done.cache_idx.astype(int)))
    print(f"{len(todo)} images to segment")
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(args.cache),)) as pool:
        for i, res in enumerate(pool.map(_one, todo, chunksize=32)):
            rows.append(res)
            if (i + 1) % 1000 == 0 or i + 1 == len(todo):
                done = pd.concat([done, pd.DataFrame(rows, columns=done.columns)], ignore_index=True)
                done.to_csv(out, index=False)
                rows = []
                print(f"  {i + 1}/{len(todo)}", flush=True)
    q = done.set_index("cache_idx")
    manifest["prior_q"] = manifest.cache_idx.map(q.prior_q)
    manifest["prior_iou_vs_gt"] = manifest.cache_idx.map(q.prior_iou_vs_gt)
    save_manifest(manifest, args.registry)
    print(f"Prior vs expert lesion mask IoU: median {np.nanmedian(done.prior_iou_vs_gt.astype(float)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
