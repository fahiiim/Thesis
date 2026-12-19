"""Grouping links lesion, patient, ISIC id, SHA-256 and near-duplicates; splits never leak."""

import numpy as np
import pandas as pd

from src.data.registry import assign_groups, assign_splits, audit, near_duplicate_pairs


def frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    lesions = rng.integers(0, 400, n)
    dx = np.array(["nv", "mel", "bkl", "bcc", "akiec", "df", "vasc"])[lesions % 7]
    df = pd.DataFrame({
        "dataset": "ham10000", "image_id": [f"ISIC_{i:07d}" for i in range(n)],
        "canonical_id": [f"ISIC_{i:07d}" for i in range(n)], "lesion_id": [f"HAM_{l:07d}" for l in lesions],
        "patient_id": pd.NA, "sha256": [f"sha{i}" for i in range(n)], "phash": rng.integers(0, 2**62, n),
        "dx": dx, "source": "ham_x", "official_split": np.nan, "has_lesion_mask": False})
    # the same images again as ISIC 2019 rows (shared ISIC ids) plus an exact copy under a new id
    dup = df.copy()
    dup["dataset"] = "isic2019"
    copy = df.iloc[:5].copy()
    copy["image_id"] = copy["canonical_id"] = [f"ISIC_9{i:06d}" for i in range(5)]
    copy["lesion_id"] = [f"X_{i}" for i in range(5)]
    copy["dataset"] = "isic2019"
    return pd.concat([df, dup, copy], ignore_index=True)


def test_groups_and_splits_do_not_leak():
    rows, stats = assign_groups(frame())
    rows = assign_splits(rows, seed=1)
    rep = audit(rows.assign(error=""), stats)
    for name in ("one_split_per_group", "no_cross_split_sha256", "no_cross_split_canonical_id",
                 "no_cross_split_lesion_id"):
        assert rep["checks"][name]["pass"], rep["checks"][name]
    # sha256 copies under new ids share the split of the original image
    for i in range(5):
        a = rows[rows.sha256 == f"sha{i}"].split.unique()
        assert len(a) == 1


def test_split_fractions_close_to_target():
    rows, _ = assign_groups(frame(3000, 1))
    rows = assign_splits(rows, seed=2)
    frac = rows[rows.dataset == "ham10000"].split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.65) < 0.05 and abs(frac["test"] - 0.15) < 0.04


def test_near_duplicate_banding_finds_close_hashes():
    base = np.array([0x0F0F0F0F0F0F0F0F, 0x0F0F0F0F0F0F0F0E, 0x7000000000000000], dtype=np.int64)
    pairs, _ = near_duplicate_pairs(base, max_dist=2)
    assert (0, 1) in pairs and all(2 not in p for p in pairs)
