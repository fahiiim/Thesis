"""Global image registry: leakage-safe grouping, one split assignment for all datasets, audit.

Groups are the connected components of links between images that share any of:
    lesion id, patient id, canonical ISIC id, file SHA-256, a listed duplicate pair,
    or a perceptual hash within ``phash_max_dist`` bits.
A group never straddles two splits, in any dataset, so a lesion that appears in HAM10000,
ISIC 2018 and ISIC 2019 receives one split everywhere.
"""

from __future__ import annotations

import hashlib

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import DX8, EXPECTED_COUNTS, TRAINING_DATASETS

SPLIT_FRACTIONS = {"train": 0.65, "val": 0.10, "cal": 0.10, "test": 0.15}
INTERNAL_SPLITS = tuple(SPLIT_FRACTIONS)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _link_on(uf: UnionFind, keys: pd.Series) -> int:
    links = 0
    for _, idx in keys.dropna().groupby(keys.dropna()).groups.items():
        idx = list(idx)
        for other in idx[1:]:
            uf.union(idx[0], other)
            links += 1
    return links


def near_duplicate_pairs(phash: np.ndarray, max_dist: int, max_bucket: int = 200) -> tuple[list[tuple[int, int]], int]:
    """Pairs within ``max_dist`` Hamming bits via pigeonhole banding (max_dist + 1 bands)."""
    valid = np.flatnonzero(phash >= 0)
    codes = phash[valid].astype(np.uint64)
    bands = max_dist + 1
    width = 64 // bands
    pairs: set[tuple[int, int]] = set()
    skipped = 0
    for b in range(bands):
        shift = np.uint64(b * width)
        mask = np.uint64((1 << (width if b < bands - 1 else 64 - b * width)) - 1)
        keys = (codes >> shift) & mask
        buckets: dict[int, list[int]] = defaultdict(list)
        for pos, key in enumerate(keys.tolist()):
            buckets[key].append(pos)
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > max_bucket:  # uninformative band value (e.g. flat images)
                skipped += 1
                continue
            m = np.asarray(members)
            xor = codes[m][:, None] ^ codes[m][None, :]
            dist = np.unpackbits(xor.view(np.uint8).reshape(len(m), len(m), 8), axis=-1).sum(-1)
            ii, jj = np.nonzero(np.triu(dist <= max_dist, 1))
            for i, j in zip(m[ii], m[jj]):
                pairs.add((int(valid[i]), int(valid[j])))
    return sorted(pairs), skipped


def assign_groups(rows: pd.DataFrame, duplicate_pairs: pd.DataFrame | None = None, phash_max_dist: int = 2,
                  registry_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    rows = rows.reset_index(drop=True)
    uf = UnionFind(len(rows))
    stats = {}
    # Lesion and patient ids are namespaced by dataset family; HAM lesion ids are shared
    # verbatim between HAM10000 and ISIC 2019 ("HAM_0000118"), ISIC ids across all ISIC sets.
    stats["lesion_links"] = _link_on(uf, rows.lesion_id.where(rows.lesion_id.notna()).astype("string"))
    stats["patient_links"] = _link_on(uf, rows.patient_id.where(rows.patient_id.notna()).astype("string"))
    stats["isic_id_links"] = _link_on(uf, rows.canonical_id)
    stats["sha256_links"] = _link_on(uf, rows.sha256)
    if duplicate_pairs is not None and len(duplicate_pairs):
        pos = defaultdict(list)
        for i, image_id in enumerate(rows.image_id):
            pos[image_id].append(i)
        n = 0
        for a, b in duplicate_pairs[["image_id_a", "image_id_b"]].itertuples(index=False):
            for i in pos.get(a, []):
                for j in pos.get(b, []):
                    uf.union(i, j)
                    n += 1
        stats["listed_duplicate_links"] = n
    phash = rows.phash.fillna(-1).astype(np.int64).to_numpy() if "phash" in rows else np.full(len(rows), -1)
    pairs, skipped = near_duplicate_pairs(phash, phash_max_dist)
    for i, j in pairs:
        uf.union(i, j)
    stats["phash_pairs"] = len(pairs)
    stats["phash_buckets_skipped"] = skipped
    roots = np.array([uf.find(i) for i in range(len(rows))])
    rows["group_id"] = pd.factorize(roots)[0]
    if registry_dir is not None:
        ids, ds = rows.image_id.to_numpy(), rows.dataset.to_numpy()
        pd.DataFrame([(ids[i], ds[i], ids[j], ds[j]) for i, j in pairs],
                     columns=["image_a", "dataset_a", "image_b", "dataset_b"]).to_csv(
            Path(registry_dir) / "near_duplicate_pairs.csv", index=False)
    sizes = rows.group_id.value_counts()
    stats["groups"] = int(len(sizes))
    stats["max_group_size"] = int(sizes.max())
    stats["groups_over_20"] = int((sizes > 20).sum())
    return rows, stats


def _stable_order(keys: list[str], seed: int) -> list[int]:
    """Order that depends only on each group's own key, never on which other datasets are loaded."""
    h = [hashlib.sha256(f"{seed}:{k}".encode()).hexdigest() for k in keys]
    return sorted(range(len(keys)), key=lambda i: h[i])


def _fill(groups: pd.DataFrame, fractions: dict[str, float], seed: int) -> dict:
    """Stratified greedy deficit split. ``groups`` has columns key, dx, size (one row per group)."""
    names = list(fractions)
    target = np.array([fractions[n] for n in names])
    out: dict = {}
    for dx in sorted(groups.dx.unique()):
        g = groups[groups.dx == dx]
        order = [g.index[i] for i in _stable_order(g.key.tolist(), seed)]
        order = sorted(order, key=lambda i: -g.at[i, "size"])  # stable sort: ties keep the hash order
        total = g["size"].sum()
        filled = np.zeros(len(names))
        for i in order:
            k = int(np.argmax((target * total - filled) / target))
            out[i] = names[k]
            filled[k] += g.at[i, "size"]
    return out


def assign_splits(rows: pd.DataFrame, seed: int, fractions: dict[str, float] = SPLIT_FRACTIONS) -> pd.DataFrame:
    """Stratified group split over groups that contain a training-dataset image, in dataset tiers.

    Tier order follows TRAINING_DATASETS (HAM10000 first, then ISIC 2019). A group belongs to the first
    tier whose dataset it contains, and is stratified and sized by that dataset's rows only. Within a
    stratum, groups are ordered by a hash of (seed, smallest canonical id in the group) and assigned
    largest-first to the split with the greatest relative deficit. So HAM10000 splits do not change when
    ISIC 2019 (or any external dataset) is added later. Groups without training-dataset images become
    ``external``; Derm7pt train/valid groups become ``concept_train`` for SCOPE concept supervision.
    """
    rows = rows.copy()
    rows["split"] = "external"
    assigned: set = set()
    split_of_group: dict = {}
    for dataset in TRAINING_DATASETS:
        sub = rows[(rows.dataset == dataset) & ~rows.group_id.isin(assigned)]
        if sub.empty:
            continue
        keyed = sub.assign(_key=sub.canonical_id.fillna(sub.image_id).astype(str))
        groups = keyed.groupby("group_id").agg(
            key=("_key", "min"), size=("_key", "size"),
            dx=("dx", lambda s: Counter(s.dropna()).most_common(1)[0][0] if s.notna().any() else "none"))
        split_of_group.update(_fill(groups, fractions, seed))
        assigned |= set(groups.index)
    has = rows.group_id.isin(assigned)
    rows.loc[has, "split"] = rows.loc[has, "group_id"].map(split_of_group)
    d7 = (rows.dataset == "derm7pt") & rows.official_split.isin(["train", "valid"]) & (rows.split == "external")
    d7_groups = set(rows.loc[d7, "group_id"])
    rows.loc[rows.group_id.isin(d7_groups) & (rows.split == "external"), "split"] = "concept_train"
    return rows


def split_stability(rows: pd.DataFrame, previous_csv: Path) -> dict:
    """Compare split assignments with a previous build (by image key); write the current assignments."""
    key = rows.dataset + ":" + rows.image_id.astype(str)
    current = pd.DataFrame({"key": key, "split": rows.split})
    report = {"previous_build": previous_csv.exists(), "compared": 0, "changed": 0, "examples": []}
    if previous_csv.exists():
        prev = pd.read_csv(previous_csv)
        both = current.merge(prev, on="key", suffixes=("", "_prev"))
        diff = both[both.split != both.split_prev]
        report.update(compared=int(len(both)), changed=int(len(diff)), examples=diff.head(10).to_dict("records"))
    current.to_csv(previous_csv, index=False)
    return report


def audit(rows: pd.DataFrame, group_stats: dict) -> dict:
    report: dict = {"group_stats": group_stats, "checks": {}, "counts": {}, "class_tables": {}}
    checks = report["checks"]
    for dataset, expected in EXPECTED_COUNTS.items():
        if dataset == "isic2018_task1":
            got = int(rows.loc[rows.dataset.isin(["ham10000", "isic2019"])].drop_duplicates("canonical_id").has_lesion_mask.sum())
            report["counts"]["isic2018/ham lesion masks"] = got
            continue
        got = int((rows.dataset == dataset).sum())
        if got:
            report["counts"][dataset] = got
            checks[f"count_{dataset}"] = {"pass": got == expected, "got": got, "expected": expected}
    errors = rows.error.fillna("").astype(str) if "error" in rows else pd.Series("", index=rows.index)
    checks["decode_errors"] = {"pass": bool((errors == "").all()), "n": int((errors != "").sum())}
    checks["labels_known_for_training"] = {
        "pass": bool(rows.loc[rows.dataset.isin(TRAINING_DATASETS), "dx"].isin(DX8).all()),
        "unknown": int((~rows.loc[rows.dataset.isin(TRAINING_DATASETS), "dx"].isin(DX8)).sum())}
    split_per_group = rows.groupby("group_id").split.nunique()
    checks["one_split_per_group"] = {"pass": bool((split_per_group == 1).all()), "violations": int((split_per_group > 1).sum())}
    internal = rows[rows.split.isin(INTERNAL_SPLITS)]
    for key in ("sha256", "canonical_id", "lesion_id", "patient_id"):
        sub = internal.dropna(subset=[key])
        n_splits = sub.groupby(key).split.nunique()
        checks[f"no_cross_split_{key}"] = {"pass": bool((n_splits <= 1).all()), "violations": int((n_splits > 1).sum())}
    conflicts = rows.dropna(subset=["dx"]).groupby("group_id").dx.nunique()
    report["label_conflict_groups"] = int((conflicts > 1).sum())
    for dataset in TRAINING_DATASETS:
        sub = rows[rows.dataset == dataset]
        if len(sub):
            table = sub.groupby(["split", "dx"]).size().unstack(fill_value=0)
            report["class_tables"][dataset] = table.to_dict(orient="index")
    report["split_counts"] = rows.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    if "source" in rows:
        report["isic2019_sources"] = rows.loc[rows.dataset == "isic2019", "source"].value_counts().to_dict()
    report["all_pass"] = all(c["pass"] for c in checks.values())
    return report


def save_manifest(rows: pd.DataFrame, registry_dir: Path) -> Path:
    registry_dir.mkdir(parents=True, exist_ok=True)
    path = registry_dir / "manifest.parquet"
    tmp = registry_dir / "manifest.tmp.parquet"  # atomic replace: a job starting mid-write never reads a partial file
    rows.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def load_manifest(registry_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(registry_dir / "manifest.parquet")


def write_json(path: Path, value) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=default) + "\n")
    tmp.replace(path)
