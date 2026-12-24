"""Grouped paired bootstrap for the preregistered endpoints (PREREGISTRATION.md, "Analysis").

The resampling unit is the lesion group: every draw picks groups with replacement, and each image is
weighted by how often its group was drawn. One draw is shared by all models scored on the same images,
so differences are paired. Intervals are 95% percentile intervals over 2,000 draws.

    w = bootstrap_weights(groups, n_boot=2000, seed=0)          # (B, n) image weights
    acc = balanced_accuracy(pred == y, y, n_classes, w)          # (B,) one statistic per draw
    noninferiority(acc_scope - acc_bb, point, margin=0.015)      # E3
"""

from __future__ import annotations

import numpy as np

from src.evaluation.rigor import holm  # noqa: F401  (Holm step-down, re-exported)

N_BOOT = 2000


def bootstrap_weights(groups: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_boot, n) integer weights: the number of times each image's group was drawn."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    g = len(uniq)
    rng = np.random.default_rng(seed)
    counts = np.empty((n_boot, g), dtype=np.int32)
    for b in range(n_boot):
        counts[b] = np.bincount(rng.integers(0, g, size=g), minlength=g)
    return counts[:, inv]


def balanced_accuracy(correct: np.ndarray, y: np.ndarray, n_classes: int, weights: np.ndarray | None = None):
    """Mean per-class recall over the classes present. ``weights`` (n,) or (B, n) gives one value per row."""
    correct = np.asarray(correct, dtype=np.float64)
    w = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights).astype(np.float64)
    recalls = []
    for c in range(n_classes):
        m = y == c
        if not m.any():
            continue
        den = w[:, m].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            recalls.append(np.where(den > 0, (w[:, m] * correct[m]).sum(1) / den, np.nan))
    out = np.nanmean(np.stack(recalls), axis=0)
    return float(out[0]) if weights is None or np.ndim(weights) == 1 else out


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-draw weighted mean of a per-image statistic (NaN images ignored)."""
    v = np.asarray(values, dtype=np.float64)
    ok = ~np.isnan(v)
    w = np.atleast_2d(weights)[:, ok].astype(np.float64)
    return (w * v[ok]).sum(1) / w.sum(1)


def interval(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.nanquantile(boot, [a, 1 - a])
    return float(lo), float(hi)


def superiority(diff_boot: np.ndarray, point: float) -> dict:
    """H1: difference > 0. One-sided bootstrap p = share of draws <= 0 (with the +1 correction)."""
    lo, hi = interval(diff_boot)
    p = (1 + np.sum(diff_boot <= 0)) / (1 + np.sum(~np.isnan(diff_boot)))
    return {"diff": float(point), "lo": lo, "hi": hi, "p": float(p), "superior": lo > 0}


def noninferiority(diff_boot: np.ndarray, point: float, margin: float) -> dict:
    """H1: difference > -margin (margin as a fraction, 0.015 = 1.5 points). Decision: lower 95% bound > -margin."""
    lo, hi = interval(diff_boot)
    p = (1 + np.sum(diff_boot <= -margin)) / (1 + np.sum(~np.isnan(diff_boot)))
    return {"diff": float(point), "lo": lo, "hi": hi, "margin": margin, "p": float(p), "noninferior": lo > -margin}
