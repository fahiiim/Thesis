"""SCOPE explanation maps sum exactly to the logit (Theorem 1)."""

import pytest
import torch

pytest.importorskip("torchvision")
from src.models.scope import SCOPE  # noqa: E402


class TinyBackbone(torch.nn.Module):
    num_features = 16

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 16, 32, stride=32)
        self.norm = torch.nn.GroupNorm(1, 16)

    def forward(self, x):
        return self.norm(self.conv(x))


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr("src.models.scope.build_backbone", lambda name, pretrained: TinyBackbone())
    torch.manual_seed(0)
    m = SCOPE("tiny", num_classes=7, num_concepts=20, residual=8, pretrained=False)
    with torch.no_grad():
        m.w_raw.normal_()
        m.v.normal_()
        m.bias.normal_()
    return m.eval()


@pytest.mark.parametrize("nonneg", [True, False])
def test_explanation_sums_to_logit(model, nonneg):
    model.nonneg_head = nonneg
    x = torch.randn(4, 3, 224, 224)
    out = model.forward_all(x)
    for c in range(7):
        target = torch.full((4,), c)
        e = model.explanation(out, target)
        recon = e.mean((1, 2)) + model.bias[target]
        torch.testing.assert_close(recon, out.logits[:, c], rtol=0, atol=1e-4)


def test_head_is_nonnegative(model):
    assert (model.W >= 0).all()


def test_residual_share_in_unit_interval(model):
    out = model.forward_all(torch.randn(2, 3, 224, 224))
    share = model.residual_share(out, out.logits.argmax(1))
    assert ((share >= 0) & (share <= 1)).all()
