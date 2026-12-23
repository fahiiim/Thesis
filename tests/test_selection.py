"""Checkpoint selection: lowest class-balanced NLL wins; NaN never wins; balanced accuracy still selectable."""

import numpy as np

from src.training.common import classification_metrics, selection_score

CLASSES = ["a", "b", "c"]


def _metrics(logits, y):
    return classification_metrics(np.asarray(logits, np.float32), np.asarray(y), CLASSES)


def test_balanced_nll_weights_classes_equally():
    y = np.array([0] * 8 + [1, 2])
    good_rare = np.zeros((10, 3)); good_rare[np.arange(10), y] = 3.0
    m = _metrics(good_rare, y)
    per_class = [-np.log(np.exp(3) / (np.exp(3) + 2))] * 3
    assert abs(m["balanced_nll"] - np.mean(per_class)) < 1e-5


def test_lower_nll_scores_higher_and_nan_loses():
    y = np.array([0, 1, 2, 0, 1, 2])
    sharp = np.eye(3)[y] * 4
    flat = np.eye(3)[y] * 1
    s_sharp = selection_score(_metrics(sharp, y), "balanced_nll")
    s_flat = selection_score(_metrics(flat, y), "balanced_nll")
    assert s_sharp > s_flat
    assert selection_score({"balanced_nll": float("nan")}, "balanced_nll") == -np.inf
    assert selection_score({"balanced_accuracy": 0.8}, "balanced_accuracy") == 0.8
