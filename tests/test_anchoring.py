"""Nested-grid rank anchoring preserves every protected set (Proposition 3) on random maps."""

import numpy as np
import pytest

from src.xai.egahf_v3 import gated_map, nested_rank_anchor, preserved
from src.xai.gated_fusion import rank_anchored_fusion


def smooth_random(rng, size=224, cells=14):
    small = rng.random((cells, cells))
    return np.kron(small, np.ones((size // cells, size // cells))) + 0.05 * rng.random((size, size))


@pytest.mark.parametrize("seed", range(200))
def test_nested_anchor_preserves_all_sets(seed):
    rng = np.random.default_rng(seed)
    neural = smooth_random(rng)
    prior = smooth_random(rng, cells=7)
    fused, info = nested_rank_anchor(neural, gated_map(neural, prior, 0.8))
    checks = preserved(neural, fused)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    assert np.isfinite(fused).all() and fused.max() == pytest.approx(1.0)
    assert info["exact"] or info["fallback"]


def test_fallback_rate_is_low():
    rng = np.random.default_rng(1234)
    fallbacks = 0
    for _ in range(100):
        neural, prior = smooth_random(rng), smooth_random(rng, cells=7)
        _, info = nested_rank_anchor(neural, gated_map(neural, prior, 0.8))
        fallbacks += info["fallback"]
    assert fallbacks <= 5


def test_projection_changes_map_when_gate_reorders():
    rng = np.random.default_rng(7)
    neural, prior = smooth_random(rng), smooth_random(rng, cells=7)
    gated = gated_map(neural, prior, 0.8)
    fused, info = nested_rank_anchor(neural, gated)
    assert info["exact"]
    assert not np.allclose(fused, neural / neural.max())  # the prior still reorders within bands


def test_single_grid_v2_still_preserves_its_grid():
    rng = np.random.default_rng(3)
    neural, prior = smooth_random(rng), smooth_random(rng, cells=7)
    out = rank_anchored_fusion(neural, gated_map(neural, prior, 0.8), patch=16)
    assert all(preserved(neural, out, grids=(16,)).values())
