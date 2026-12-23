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


def test_residual_logit_penalty_is_scale_free_and_shift_invariant(model):
    """The residual-logit penalty must not drop when U grows and V shrinks by the same factor, must
    ignore a class-constant residual offset (softmax cannot see it), and must be 0 without a residual."""
    from src.models.losses import LossConfig, scope_regularisers

    x = torch.randn(3, 3, 224, 224)
    y = torch.tensor([0, 3, 6])
    mbits = torch.zeros(3, 256, 256, dtype=torch.uint8)
    art = torch.zeros(3, 256, 256)
    cfg = LossConfig(align=0, artifact=0)
    out = model.forward_all(x)
    base = scope_regularisers(model, out, y, mbits, art, cfg)["residual_logit"]
    assert base > 0
    import dataclasses
    ev = out.evidence.clone()
    ev[:, model.k:] *= 4.0
    scaled = dataclasses.replace(out, evidence=ev)
    with torch.no_grad():
        model.v /= 4.0
    torch.testing.assert_close(scope_regularisers(model, scaled, y, mbits, art, cfg)["residual_logit"], base)
    with torch.no_grad():
        model.v.copy_(model.v.mean(0, keepdim=True).expand_as(model.v))  # every class gets the same residual
    assert scope_regularisers(model, model.forward_all(x), y, mbits, art, cfg)["residual_logit"] < 1e-5


def test_decision_residual_share_ignores_class_constant_evidence(model):
    """A residual that adds the same amount to every class has decision share 0 (plain share > 0)."""
    out = model.forward_all(torch.randn(2, 3, 224, 224))
    target = out.logits.argmax(1)
    d = model.decision_residual_share(out, target)
    assert ((d >= 0) & (d <= 1)).all()
    with torch.no_grad():
        model.v.copy_(model.v.mean(0, keepdim=True).expand_as(model.v))
    out = model.forward_all(torch.randn(2, 3, 224, 224))
    target = out.logits.argmax(1)
    assert (model.residual_share(out, target) > 0.01).all()
    assert (model.decision_residual_share(out, target) < 1e-5).all()


def test_additive_head_gets_its_own_learning_rate(model):
    """W, V and b sit in one no-decay group at optim.lr_additive; nothing else does."""
    from scripts.train import param_groups

    cfg = {"optim": {"lr_backbone": 1e-4, "lr_head": 3e-4, "lr_additive": 1e-2, "weight_decay": 0.05}}
    groups = {g["name"]: g for g in param_groups(model, cfg)}
    add = groups["additive_nodecay"]
    assert add["lr"] == 1e-2 and add["weight_decay"] == 0.0
    assert {id(p) for p in add["params"]} == {id(model.w_raw), id(model.v), id(model.bias)}
    total = sum(len(g["params"]) for g in groups.values())
    assert total == sum(1 for p in model.parameters() if p.requires_grad)


def test_concept_only_logits_drop_the_residual(model):
    """Concept-only logits equal the full logits minus the residual part; their gradient never reaches V."""
    out = model.forward_all(torch.randn(2, 3, 224, 224))
    res = out.evidence[:, model.k:].mean((2, 3)) @ model.v.T
    torch.testing.assert_close(model.concept_logits_only(out) + res, out.logits, rtol=0, atol=1e-5)
    model.concept_logits_only(out).sum().backward()
    assert model.v.grad is None or model.v.grad.abs().max() == 0
    assert model.w_raw.grad.abs().max() > 0
