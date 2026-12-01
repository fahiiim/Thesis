"""
Evidence-Gated Hybrid Attention Fusion (EG-HAF).

    M = (N + floor) * g,   g = 1 - kappa + kappa * P,   kappa = kappa_max * q * c_y
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS = 1e-6

DEFAULT_CLASS_APPLICABILITY: dict[str, float] = {
    "mel": 1.0, "nv": 1.0, "bkl": 0.5, "akiec": 0.25, "bcc": 0.25, "df": 0.25, "vasc": 0.0,
}


def leakage_bound(sigma_a: float, sigma_s: float, sigma_b: float | None = None) -> float:
    """Deterministic bound on |r(log M, log M') - r(log N_eps, log N'_eps)| (Proposition 2)."""
    sigma_b = sigma_a if sigma_b is None else sigma_b
    if sigma_s >= min(sigma_a, sigma_b):
        return float("inf")
    d_min = (sigma_a - sigma_s) * (sigma_b - sigma_s)
    d_max = (sigma_a + sigma_s) * (sigma_b + sigma_s)
    leak = sigma_s * (sigma_a + sigma_b + sigma_s) / d_min
    scale = max(sigma_a * sigma_b / d_min - 1.0, 1.0 - sigma_a * sigma_b / d_max)
    return float(leak + scale)


def kappa_for_leakage(delta: float, sigma_a: float) -> float:
    """Largest kappa with worst-case leakage 4 rho / (1 - rho)^2 <= delta (symmetric case)."""
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    b = 2.0 * delta + 4.0
    rho = (b - math.sqrt(b * b - 4.0 * delta * delta)) / (2.0 * delta)
    sigma_s_max = rho * sigma_a
    return float(1.0 - math.exp(-2.0 * sigma_s_max))


def convex_leakage_rho(lmbda: float, sigma_n: float, sigma_p: float) -> float:
    """rho for the legacy additive fusion; explains the monotone full-randomisation curve of Table 4."""
    if lmbda >= 1.0:
        return float("inf")
    return lmbda * sigma_p / ((1.0 - lmbda) * sigma_n + EPS)


@dataclass
class FusionOutput:
    fused: np.ndarray
    gate: np.ndarray
    kappa: float


class EvidenceGatedFusion:
    def __init__(
        self,
        kappa_max: float = 0.5,
        class_applicability: dict[str, float] | None = None,
        use_quality: bool = True,
        floor: float = 0.01,
    ) -> None:
        if not 0.0 <= kappa_max < 1.0:
            raise ValueError("kappa_max must be in [0, 1)")
        self.kappa_max = kappa_max
        self.floor = floor
        self.class_applicability = class_applicability or DEFAULT_CLASS_APPLICABILITY
        self.use_quality = use_quality

    def effective_kappa(self, class_name: str | None, quality: float | None) -> float:
        c = 1.0 if class_name is None else float(self.class_applicability.get(class_name, 0.0))
        q = 1.0 if (quality is None or not self.use_quality) else float(np.clip(quality, 0.0, 1.0))
        return self.kappa_max * c * q

    def fuse(
        self,
        neural: np.ndarray,
        prior: np.ndarray,
        class_name: str | None = None,
        quality: float | None = None,
        renormalise: bool = True,
    ) -> FusionOutput:
        if neural.shape != prior.shape:
            raise ValueError(f"shape mismatch {neural.shape} vs {prior.shape}")
        n = np.clip(neural.astype(np.float32), 0.0, 1.0)
        p = np.clip(prior.astype(np.float32), 0.0, 1.0)
        kappa = self.effective_kappa(class_name, quality)
        gate = (1.0 - kappa) + kappa * p
        fused = (n + self.floor) * gate
        if renormalise:
            fused = fused / (fused.max() + EPS)
        return FusionOutput(fused.astype(np.float32), gate.astype(np.float32), kappa)


def log_domain_stats(neural: np.ndarray, gate: np.ndarray, floor: float = 0.01) -> tuple[float, float]:
    return float(np.log(neural + floor).std()), float(np.log(gate).std())


def _patch_blocks(attribution: np.ndarray, patch: int) -> np.ndarray:
    height, width = attribution.shape
    if patch < 1 or height % patch or width % patch:
        raise ValueError("Patch width must divide both map dimensions.")
    return attribution.reshape(height // patch, patch, width // patch, patch).transpose(0, 2, 1, 3)


def patch_order(attribution: np.ndarray, patch: int) -> np.ndarray:
    scores = _patch_blocks(attribution, patch).mean(axis=(2, 3), dtype=np.float64).ravel()
    return np.argsort(-scores, kind="stable")


def anchor_cuts(patches: int, fractions: tuple[float, ...]) -> tuple[int, ...]:
    """Cuts in descending patch order that protect both tails at each fraction."""
    if any(not 0 < fraction <= 0.5 for fraction in fractions):
        raise ValueError("Protected fractions must lie in (0, 0.5].")
    counts = [round(fraction * patches) for fraction in fractions]
    return tuple(sorted((set(counts) | {patches - count for count in counts}) - {0, patches}))


def rank_anchored_fusion(neural: np.ndarray, gated: np.ndarray, patch: int = 16,
                         fractions: tuple[float, ...] = (0.10, 0.25, 0.50)) -> np.ndarray:
    """Let the gated map reorder patches only inside bands of the neural ranking.

    The gated patch means are reassigned in descending order to the constrained
    permutation. Rescaling a patch keeps its gated pixel pattern within that patch.
    A flat neural map is returned unchanged, since it provides no ordering signal.
    """
    if neural.shape != gated.shape or neural.ndim != 2:
        raise ValueError("Neural and gated maps must have the same two-dimensional shape.")
    if not np.isfinite(neural).all() or not np.isfinite(gated).all():
        raise ValueError("Attributions must be finite.")
    blocks = _patch_blocks(gated, patch).astype(np.float64)
    prior_means = blocks.mean(axis=(2, 3)).ravel()
    neural_order = patch_order(neural, patch)
    cuts = anchor_cuts(len(neural_order), fractions)
    if np.ptp(neural) <= 1e-7:
        return neural.copy()

    order = np.concatenate([band[np.argsort(-prior_means[band], kind="stable")]
                            for band in np.split(neural_order, cuts)])
    if np.array_equal(order, patch_order(gated, patch)):
        return gated.copy()

    # Keep exact ties in the gated scores from breaking the constrained order.
    ordered_means = np.sort(prior_means)[::-1] + 1e-7 * np.arange(len(order), 0, -1)
    target = np.empty_like(prior_means)
    target[order] = ordered_means
    flat = blocks.reshape(-1, patch, patch)
    positive = prior_means > 0
    flat[positive] *= (target[positive] / prior_means[positive])[:, None, None]
    flat[~positive] = target[~positive, None, None]
    raster = flat.reshape(blocks.shape).transpose(0, 2, 1, 3).reshape(neural.shape)
    return raster / raster.max()
