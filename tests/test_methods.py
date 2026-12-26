"""Batched input-gradient path steps equal one step per call; FastModel pads without changing outputs."""

import pytest
import torch

from src.models.scope import BlackBox
from src.xai.fast import FastModel
from src.xai.methods import _input_grads


class TinyBackbone(torch.nn.Module):
    num_features = 8

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, 8, stride=8)
        self.norm = torch.nn.GroupNorm(1, 8)

    def forward(self, x):
        return self.norm(self.conv(x))


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("src.models.scope.build_backbone", lambda name, pretrained: TinyBackbone())
    torch.manual_seed(0)
    return BlackBox("tiny", num_classes=5, pretrained=False).eval()


def test_batched_input_grads_match_sequential(model):
    x = torch.randn(3, 3, 32, 32)
    target = torch.tensor([0, 2, 4])
    points = [x * a for a in torch.linspace(0.1, 1, 7)]
    one = _input_grads(model, points, target, per_call=1)
    many = _input_grads(model, points, target, per_call=32)
    for a, b in zip(one, many):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_fast_model_padding_is_transparent(model):
    fast = FastModel(model, chunk=4, compile=False)
    x = torch.randn(6, 3, 32, 32)
    torch.testing.assert_close(fast(x), model(x), rtol=1e-5, atol=1e-6)


def test_frozen_weights_give_identical_maps(model):
    """run_xai_suite freezes the weights (2026-12-26): every gradient-based map must be unchanged."""
    import copy

    from src.xai.methods import METHODS
    torch.manual_seed(1)
    x = torch.randn(2, 3, 32, 32)
    target = torch.tensor([1, 3])
    frozen = copy.deepcopy(model)
    for p in frozen.parameters():
        p.requires_grad_(False)
    for name in ("integrated_gradients", "smoothgrad", "gradient_shap"):
        torch.testing.assert_close(METHODS[name](frozen, x, target), METHODS[name](model, x, target), rtol=1e-5, atol=1e-6)
