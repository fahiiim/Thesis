"""Localization metrics on known inputs, and agreement with Quantus when it is installed."""

import numpy as np
import pytest

from src.evaluation.suite import localization


def test_perfect_map():
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 1
    m = localization(mask.astype(float), mask)
    assert m["am_iou"] == pytest.approx(1.0) and m["energy_in_mask"] == pytest.approx(1.0) and m["pointing"] == 1.0


def test_inverted_map():
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 1
    m = localization(1.0 - mask, mask)
    assert m["am_iou"] == pytest.approx(0.0) and m["pointing"] == 0.0


def test_energy_matches_quantus_relevance_mass():
    quantus = pytest.importorskip("quantus")
    rng = np.random.default_rng(0)
    attr = rng.random((1, 1, 32, 32)).astype(np.float32)
    mask = np.zeros((1, 1, 32, 32), np.float32)
    mask[..., 4:20, 6:26] = 1
    ours = localization(attr[0, 0], mask[0, 0])["energy_in_mask"]
    theirs = quantus.RelevanceMassAccuracy(disable_warnings=True)(
        model=None, x_batch=np.zeros((1, 3, 32, 32), np.float32), y_batch=np.array([0]),
        a_batch=attr, s_batch=mask)[0]
    assert ours == pytest.approx(theirs, abs=1e-5)
