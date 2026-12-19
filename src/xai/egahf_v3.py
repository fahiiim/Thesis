"""EG-HAF v3: learned evidence gate + nested-grid rank anchoring by exact projection.

Rank anchoring v2 (``rank_anchored_fusion``) protects top/bottom patch sets on one grid with a
heuristic reordering. v3 protects them on several nested grids at once (default 32, 16 and 8 px
cells at 224 px, i.e. 7x7 inside 14x14 inside 28x28) and returns the *closest* map that does so.

Let g be the vector of gated-map means over the finest cells. For every grid G and protected
cut k, the feasible set
    C_{G,k} = { v : exists t, (A_G v)_i >= t + d/2 for i in Top_k^N(G), (A_G v)_j <= t - d/2 otherwise }
(A_G averages fine cells into the cells of G; Top_k^N is the neural top-k set on G) is convex.
Dykstra's alternating projection converges to argmin_{v in cap C} ||v - g||, the Euclidean
projection of the gated map onto the maps that preserve every protected set (Proposition 3).
Each single-set projection is exact: a uniform shift inside each coarse cell (the minimum-norm
way to move a cell mean) found by a 1-D convex threshold search.

At protected budgets the most- and least-relevant-first perturbation inputs are therefore
identical to the neural map's, on every protected grid, so deletion/insertion curves agree there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.xai.gated_fusion import anchor_cuts, patch_order

DEFAULT_GRIDS = (32, 16, 8)
DEFAULT_FRACTIONS = (0.10, 0.25, 0.50)


def cell_means(attr: np.ndarray, cell: int) -> np.ndarray:
    h, w = attr.shape
    if h % cell or w % cell:
        raise ValueError(f"cell {cell} must divide {attr.shape}")
    return attr.reshape(h // cell, cell, w // cell, cell).mean(axis=(1, 3), dtype=np.float64)


def _aggregate(fine: np.ndarray, factor: int) -> np.ndarray:
    gh, gw = fine.shape
    return fine.reshape(gh // factor, factor, gw // factor, factor).mean(axis=(1, 3))


def _expand(coarse: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(coarse, factor, 0), factor, 1)


def _threshold_projection(u: np.ndarray, top: np.ndarray, half_gap: float) -> np.ndarray:
    """Project u (flat) onto {exists t: u[top] >= t + h, u[~top] <= t - h}."""
    a, b = u[top], u[~top]
    if a.size == 0 or b.size == 0 or a.min() - b.max() >= 2 * half_gap:
        return u.copy()
    # f'(t) = sum_S (t+h-a)_+ - sum_R (b-t+h)_+ is monotone and piecewise linear:
    # Newton steps on it are exact once the active sets stop changing.
    t = 0.5 * (a.min() + b.max())
    for _ in range(64):
        act_a, act_b = t + half_gap > a, b > t - half_gap
        grad = (t + half_gap - a)[act_a].sum() - (b - t + half_gap)[act_b].sum()
        slope = act_a.sum() + act_b.sum()
        if slope == 0 or abs(grad) < 1e-15:
            break
        t_new = t - grad / slope
        if abs(t_new - t) < 1e-15:
            break
        t = t_new
    out = u.copy()
    out[top] = np.maximum(a, t + half_gap)
    out[~top] = np.minimum(b, t - half_gap)
    return out


@dataclass
class Constraint:
    factor: int          # fine cells per coarse cell side
    top: np.ndarray      # flat boolean top-k set on this grid (neural order)


def build_constraints(neural: np.ndarray, grids=DEFAULT_GRIDS, fractions=DEFAULT_FRACTIONS) -> list[Constraint]:
    fine = min(grids)
    if any(g % fine for g in grids):
        raise ValueError("Grids must be nested: every cell size must be a multiple of the finest.")
    cons = []
    for g in sorted(grids, reverse=True):
        order = patch_order(neural, g)
        for k in anchor_cuts(len(order), fractions):
            top = np.zeros(len(order), bool)
            top[order[:k]] = True
            cons.append(Constraint(g // fine, top))
    return cons


def _project_onto(v: np.ndarray, c: Constraint, half_gap: float) -> np.ndarray:
    u = _aggregate(v, c.factor) if c.factor > 1 else v
    shape = u.shape
    target = _threshold_projection(u.ravel(), c.top, half_gap).reshape(shape)
    shift = target - u
    return v + (_expand(shift, c.factor) if c.factor > 1 else shift)


def _satisfied(v: np.ndarray, c: Constraint, half_gap: float) -> bool:
    u = (_aggregate(v, c.factor) if c.factor > 1 else v).ravel()
    return bool(u[c.top].min() - u[~c.top].max() >= 2 * half_gap)


def preserved(neural: np.ndarray, fused: np.ndarray, grids=DEFAULT_GRIDS, fractions=DEFAULT_FRACTIONS) -> dict:
    """Exact check of every protected top-k and bottom-k set: {(grid, k, 'top'|'bottom'): bool}."""
    out = {}
    for g in grids:
        on, of = patch_order(neural, g), patch_order(fused, g)
        n = len(on)
        for frac in fractions:
            k = round(frac * n)
            if k == 0:
                continue
            out[(g, frac, "top")] = set(on[:k]) == set(of[:k])
            out[(g, frac, "bottom")] = set(on[n - k:]) == set(of[n - k:])
    return out


def nested_rank_anchor(neural: np.ndarray, gated: np.ndarray, grids=DEFAULT_GRIDS, fractions=DEFAULT_FRACTIONS,
                       gap: float = 1e-4, max_sweeps: int = 3000, tol: float = 1e-10) -> tuple[np.ndarray, dict]:
    """Return (map, info). ``info['exact']`` is True when every protected set holds exactly.

    If the projection does not certify within ``max_sweeps`` the neural map is returned
    (it trivially preserves every set) and ``info['fallback']`` is True, so coverage is reported.
    """
    if neural.shape != gated.shape or neural.ndim != 2:
        raise ValueError("neural and gated must be equal 2-D maps")
    if np.ptp(neural) <= 1e-7:
        return neural.copy(), {"exact": True, "fallback": False, "sweeps": 0, "flat_neural": True}
    fine = min(grids)
    scale = max(float(gated.max()), 1e-12)
    g = cell_means(gated / scale, fine)
    cons = build_constraints(neural, grids, fractions)
    v = g.copy()
    incr = [np.zeros_like(v) for _ in cons]
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        prev = v.copy()
        for i, c in enumerate(cons):  # Dykstra: correction terms make the limit the true projection
            y = _project_onto(v + incr[i], c, gap / 2)
            incr[i] = v + incr[i] - y
            v = y
        if np.abs(v - prev).max() < tol:
            break
        if sweeps % 25 == 0 and np.abs(v - prev).max() < 1e-7 and all(
                _satisfied(v, c, gap / 4) for c in cons):
            break
    # Dykstra only reaches the intersection in the limit: the last-visited constraint holds exactly but the
    # others may still be off by ~1e-9. Polish with plain cyclic projections (POCS) until every constraint
    # holds with a real margin, so the ordering survives normalisation and the float32 cast.
    polish = 0
    while polish < 500 and not all(_satisfied(v, c, gap / 4) for c in cons):
        for c in cons:
            v = _project_onto(v, c, gap / 2)
        polish += 1
    v = v - v.min() + 1e-3  # a common shift leaves every cell-mean ordering unchanged
    gm = cell_means(gated / scale, fine)
    ratio = np.where(gm > 1e-12, v / np.maximum(gm, 1e-12), 0.0)
    out = (gated / scale) * _expand(ratio, fine)
    flat_cells = gm <= 1e-12
    if flat_cells.any():
        out = np.where(_expand(flat_cells, fine), _expand(v, fine), out)
    out = (out / out.max()).astype(np.float32)
    checks = preserved(neural, out, grids, fractions)  # certify the array that is returned
    exact = all(checks.values())
    info = {"exact": exact, "fallback": not exact, "sweeps": sweeps, "polish_sweeps": polish, "flat_neural": False,
            "distance": float(np.linalg.norm(v - v.mean() - (g - g.mean())))}
    if not exact:
        return (neural / max(neural.max(), 1e-12)).astype(np.float32), info
    return out, info


# ----------------------------------------------------------------------------- learned gate
DEFAULT_KAPPA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def gate(prior: np.ndarray, kappa: float) -> np.ndarray:
    return (1.0 - kappa) + kappa * np.clip(prior, 0, 1)


def gated_map(neural: np.ndarray, prior: np.ndarray, kappa: float, floor: float = 0.01) -> np.ndarray:
    n = np.clip(neural, 0, None)
    n = n / max(n.max(), 1e-12)
    return (n + floor) * gate(prior, kappa)


def fit_class_gates(records: pd.DataFrame, srg_margin: float = 0.02, folds: int = 5, seed: int = 0) -> dict:
    """Choose kappa per class: max mean AM-IoU subject to mean SRG drop <= ``srg_margin`` vs kappa=0.

    ``records`` columns: group_id, cls, kappa, am_iou, srg (one row per image x kappa, validation only).
    Returns {'kappa': {cls: k}, 'cv': per-class held-out IoU gain} using group-wise K-fold CV.
    """
    def choose(df: pd.DataFrame) -> float:
        base = df[df.kappa == 0].set_index("group_id")
        best_k, best_iou = 0.0, -np.inf
        for k, sub in df.groupby("kappa"):
            sub = sub.set_index("group_id")
            common = sub.index.intersection(base.index)
            drop = (base.loc[common, "srg"] - sub.loc[common, "srg"]).mean()
            iou = sub.loc[common, "am_iou"].mean()
            if drop <= srg_margin and iou > best_iou:
                best_k, best_iou = float(k), iou
        return best_k

    out, cv = {}, {}
    rng = np.random.default_rng(seed)
    for cls, df in records.groupby("cls"):
        df = df.groupby(["group_id", "kappa"], as_index=False)[["am_iou", "srg"]].mean()
        out[cls] = choose(df)
        groups = df.group_id.unique()
        fold_of = dict(zip(groups, rng.permutation(len(groups)) % folds))
        gains = []
        for f in range(folds):
            held = df.group_id.map(fold_of) == f
            if held.sum() == 0 or (~held).sum() == 0:
                continue
            k = choose(df[~held])
            h = df[held]
            gains.append(h[h.kappa == k].am_iou.mean() - h[h.kappa == 0].am_iou.mean())
        cv[cls] = float(np.mean(gains)) if gains else float("nan")
    return {"kappa": out, "cv_heldout_iou_gain": cv, "srg_margin": srg_margin}


class EvidenceGatedFusionV3:
    def __init__(self, kappa_by_class: dict[str, float], grids=DEFAULT_GRIDS, fractions=DEFAULT_FRACTIONS,
                 floor: float = 0.01) -> None:
        self.kappa_by_class, self.grids, self.fractions, self.floor = kappa_by_class, grids, fractions, floor

    def __call__(self, neural: np.ndarray, prior: np.ndarray, class_name: str) -> tuple[np.ndarray, dict]:
        g = gated_map(neural, prior, self.kappa_by_class.get(class_name, 0.0), self.floor)
        return nested_rank_anchor(neural, g, self.grids, self.fractions)
