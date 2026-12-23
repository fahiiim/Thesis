"""Class-balanced BCTS undoes a constant class bias that plain NLL keeps for an imbalanced split."""

import numpy as np

from src.utils.calibration import BiasCorrectedTemperature, fit_scaler


def _data(seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(3, size=4000, p=[0.8, 0.15, 0.05])
    logits = rng.normal(size=(4000, 3)).astype(np.float32)
    logits[np.arange(4000), y] += 2.0
    logits[:, 0] += 1.5  # a model that leans towards the majority class
    return logits, y


def _bal_acc(pred, y):
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])


def test_balanced_bcts_improves_balanced_accuracy():
    logits, y = _data()
    counts = np.bincount(y, minlength=3)
    plain = fit_scaler(BiasCorrectedTemperature(3), logits, y)
    bal = fit_scaler(BiasCorrectedTemperature(3), logits, y, class_weight=len(y) / (3 * counts))
    raw = _bal_acc(logits.argmax(1), y)
    assert _bal_acc(bal.probs(logits).argmax(1), y) > raw + 0.03
    assert _bal_acc(bal.probs(logits).argmax(1), y) > _bal_acc(plain.probs(logits).argmax(1), y)
    b = bal.bias.detach().numpy()
    assert b[0] < b[1] and b[0] < b[2]  # the majority-class lean is removed


def test_unweighted_fit_unchanged():
    logits, y = _data(1)
    a = fit_scaler(BiasCorrectedTemperature(3), logits, y)
    b = fit_scaler(BiasCorrectedTemperature(3), logits, y, class_weight=None)
    np.testing.assert_allclose(a.bias.detach().numpy(), b.bias.detach().numpy(), atol=1e-6)
