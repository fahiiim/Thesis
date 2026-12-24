"""Grouped paired bootstrap used for the preregistered endpoints."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.evaluation.stats import (balanced_accuracy, bootstrap_weights, holm, interval, noninferiority,
                                  superiority, weighted_mean)


def test_weights_resample_whole_groups():
    groups = np.array([5, 5, 5, 9, 9, 2])
    w = bootstrap_weights(groups, n_boot=200, seed=1)
    assert w.shape == (200, 6)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 1] == w[:, 2]).all() and (w[:, 3] == w[:, 4]).all()
    # every draw picks exactly 3 groups
    per_group = np.stack([w[:, 0], w[:, 3], w[:, 5]], 1)
    assert (per_group.sum(1) == 3).all()


def test_weights_are_reproducible():
    g = np.arange(30) // 3
    np.testing.assert_array_equal(bootstrap_weights(g, 50, seed=7), bootstrap_weights(g, 50, seed=7))


def test_balanced_accuracy_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    pred = np.where(rng.random(300) < 0.7, y, rng.integers(0, 4, 300))
    assert np.isclose(balanced_accuracy(pred == y, y, 4), balanced_accuracy_score(y, pred))
    # unit weights reproduce the point estimate; integer weights equal duplicating images
    w = rng.integers(0, 3, 300)
    dup = np.repeat(np.arange(300), w)
    assert np.isclose(balanced_accuracy(pred == y, y, 4, w[None])[0], balanced_accuracy_score(y[dup], pred[dup]))


def test_balanced_accuracy_skips_classes_missing_from_a_draw():
    y = np.array([0, 0, 1, 1, 2])
    correct = np.array([1, 0, 1, 1, 0])
    w = np.array([[1, 1, 1, 1, 0]])  # class 2 not drawn: mean over classes 0 and 1
    assert np.isclose(balanced_accuracy(correct, y, 3, w)[0], (0.5 + 1.0) / 2)


def test_weighted_mean_ignores_nan():
    v = np.array([1.0, np.nan, 3.0])
    assert np.isclose(weighted_mean(v, np.array([[1, 5, 1]]))[0], 2.0)


def test_noninferiority_decision_follows_the_lower_bound():
    rng = np.random.default_rng(0)
    ok = noninferiority(rng.normal(-0.005, 0.004, 2000), -0.005, margin=0.015)
    bad = noninferiority(rng.normal(-0.03, 0.01, 2000), -0.03, margin=0.015)
    assert ok["noninferior"] and ok["lo"] > -0.015 and ok["p"] < 0.05
    assert not bad["noninferior"] and bad["p"] > 0.5


def test_superiority_and_interval():
    rng = np.random.default_rng(0)
    d = rng.normal(0.02, 0.005, 4000)
    s = superiority(d, 0.02)
    lo, hi = interval(d)
    assert s["superior"] and s["lo"] == lo and lo < 0.02 < hi


def test_holm_is_monotone_and_capped():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj["a"] == 0.04 and adj["c"] == 0.09 and adj["b"] == 0.09 and adj["d"] == 0.5
