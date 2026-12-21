"""Phase 0: build the global registry, the 256-px memmap cache and the leakage audit.

Expected layout (one folder per dataset, any internal structure from the official zip files):
    data/raw/ham10000/   HAM10000_metadata.csv, image parts, Tschandl *_segmentation.png
    data/raw/isic2018/   Task 1 lesion masks and Task 2 attribute masks (training)
    data/raw/isic2019/   ISIC_2019_Training_{Input/,GroundTruth.csv,Metadata.csv}
    data/raw/isic2020/   ISIC_2020_Training_GroundTruth_v2.csv, JPEGs, duplicates CSV   (optional)
    data/raw/bcn20000/   metadata CSV + images                                            (optional)
    data/raw/ph2/  data/raw/derm7pt/  data/raw/pad_ufes20/  data/raw/ddi/                 (optional)

    python -m scripts.prepare_data            # build or reuse the cache, then regroup and audit
Re-running reuses the image cache when the set of files is unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cache import build_cache, hash_files, open_cache
from src.data.registry import assign_groups, assign_splits, audit, save_manifest, split_stability, write_json
from src.data.schema import CONCEPTS, ISIC18_ATTR_TO_CONCEPT, ISIC18_ATTRIBUTES
from src.data.sources import LOADERS, load_ham10000_masks, load_isic2018_masks, load_isic2020_duplicates

REQUIRED = ("ham10000", "isic2019")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--registry", type=Path, default=Path("data/registry"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--workers", type=int)
    p.add_argument("--phash-dist", type=int, default=2)
    p.add_argument("--split-seed", type=int, default=20261219)
    p.add_argument("--allow-missing-required", action="store_true", help="Only for synthetic smoke data")
    p.add_argument("--allow-missing", action="store_true",
                   help="Build with the datasets present now (e.g. HAM10000 before ISIC 2019 finishes downloading); "
                        "official counts are still checked. Re-run later: splits and cache indices stay stable.")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], help="datasets to leave out of this build (e.g. still downloading)")
    return p.parse_args(argv)


def merge_masks(rows: pd.DataFrame, masks: pd.DataFrame) -> pd.DataFrame:
    if masks.empty:
        return rows
    masks = masks.drop_duplicates("canonical_id").set_index("canonical_id")
    for col in masks.columns:
        mapped = rows.canonical_id.map(masks[col])
        rows[col] = rows[col].fillna(mapped) if col in rows else mapped
    return rows


def main(argv=None) -> int:
    args = parse_args(argv)
    frames, missing = [], []
    for name, loader in LOADERS.items():
        root = args.raw / name
        if not root.exists() or name in args.skip:
            missing.append(name)
            continue
        print(f"Loading {name} from {root}", flush=True)
        frames.append(loader(root))
    absent_required = [d for d in REQUIRED if d in missing]
    if absent_required and not (args.allow_missing_required or args.allow_missing):
        raise SystemExit(f"Required datasets missing: {absent_required}. Download them first (scripts/download_open_data.sh).")
    print(f"Not present (skipped): {missing}")
    rows = pd.concat(frames, ignore_index=True)
    if (args.raw / "ham10000").exists():
        rows = merge_masks(rows, load_ham10000_masks(args.raw / "ham10000"))
    if (args.raw / "isic2018").exists():
        rows = merge_masks(rows, load_isic2018_masks(args.raw / "isic2018"))

    print(f"Hashing {len(rows)} files", flush=True)
    rows["sha256"] = hash_files(rows.path.tolist(), args.workers or 8)
    rows = build_cache(rows, args.cache, workers=args.workers, rebuild=args.rebuild_cache)

    # ISIC 2018 attribute masks also define image-level concept labels (present iff any pixel).
    _, masks = open_cache(args.cache)
    sel = rows.index[rows.has_attr_masks.fillna(False)]
    if len(sel):
        cidx = rows.loc[sel, "cache_idx"].astype(int).to_numpy()
        for attribute, bit in ISIC18_ATTRIBUTES.items():
            present = np.array([bool(((masks[c] >> bit) & 1).any()) for c in cidx], float)
            rows.loc[sel, f"c_{ISIC18_ATTR_TO_CONCEPT[attribute]}"] = present

    args.registry.mkdir(parents=True, exist_ok=True)
    dup = load_isic2020_duplicates(args.raw / "isic2020") if (args.raw / "isic2020").exists() else None
    rows, gstats = assign_groups(rows, dup, args.phash_dist, registry_dir=args.registry)
    rows = assign_splits(rows, args.split_seed)
    for c in CONCEPTS:
        rows[f"c_{c}"] = rows[f"c_{c}"].astype(float)
    for col in rows.columns:
        if rows[col].dtype == object:
            rows[col] = rows[col].astype("string")
    report = audit(rows, gstats)
    if args.allow_missing_required:  # synthetic smoke data: official counts cannot match
        for name in [k for k in report["checks"] if k.startswith("count_")]:
            report["checks"][name]["pass"] = True
            report["checks"][name]["note"] = "skipped (synthetic)"
        report["all_pass"] = all(c["pass"] for c in report["checks"].values())
    stab = split_stability(rows, args.registry / "split_assignments.csv")
    report["checks"]["split_stable_vs_previous_build"] = {
        "pass": stab["changed"] == 0, "compared": stab["compared"], "changed": stab["changed"]}
    report["split_stability"] = stab
    report["all_pass"] = all(c["pass"] for c in report["checks"].values())
    report["split_seed"] = args.split_seed
    report["datasets_missing"] = missing
    path = save_manifest(rows, args.registry)
    write_json(args.registry / "audit.json", report)
    lines = [f"# Phase 0 data audit\n", f"Manifest: `{path}` ({len(rows)} rows, {rows.cache_idx.nunique()} cached images)\n",
             f"**Overall: {'PASS' if report['all_pass'] else 'FAIL'}**\n", "| Check | Result | Detail |", "|---|---|---|"]
    for name, c in report["checks"].items():
        detail = ", ".join(f"{k}={v}" for k, v in c.items() if k != "pass")
        lines.append(f"| {name} | {'PASS' if c['pass'] else 'FAIL'} | {detail} |")
    lines += ["", f"Grouping: {gstats}", "", "Split counts per dataset:", "",
              pd.DataFrame(report["split_counts"]).T.fillna(0).astype(int).to_markdown(), ""]
    if "isic2019_sources" in report:
        lines += [f"ISIC 2019 sources: {report['isic2019_sources']}", ""]
    (args.registry / "audit.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
