"""Interpretable baselines (CPU): PIP-Net recipe pieces, B-cos loss, two-view augmentation, XAI method routing."""

import pytest
import torch
import torch.nn.functional as F

from src.data.augment import AugConfig, prepare, prepare_pair
from src.models.losses import LossConfig, class_loss
from src.models.pipnet import INFERENCE_THRESHOLD, PIPNet, pipnet_losses
from src.xai.methods import METHODS, NEEDS_BACKBONE_TAPS, methods_for


@pytest.fixture(scope="module")
def pipnet():
    torch.manual_seed(0)
    return PIPNet(num_classes=7, pretrained=False)


def test_pipnet_architecture_matches_official(pipnet):
    x = torch.randn(2, 3, 224, 224)
    proto = pipnet.prototypes(x)
    assert proto.shape == (2, 768, 26, 26)  # convnext_tiny_26: 768 prototypes on a 26 x 26 grid
    torch.testing.assert_close(proto.sum(1), torch.ones(2, 26, 26))  # softmax over prototypes per location
    w = pipnet.classification.weight
    assert abs(float(w.detach().mean()) - 1.0) < 0.01 and abs(float(w.detach().std()) - 0.1) < 0.01  # N(1, 0.1)
    assert float(pipnet.classification.normalization_multiplier) == 2.0
    assert not pipnet.classification.normalization_multiplier.requires_grad


def test_pipnet_param_parts_partition_all_parameters(pipnet):
    parts = pipnet.param_parts()
    ids = [id(p) for ps in parts.values() for p in ps]
    trainable = [id(p) for p in pipnet.parameters() if p.requires_grad]
    assert len(ids) == len(set(ids)) and set(ids) == set(trainable)
    assert all(n.startswith(("6", "7")) for n, p in pipnet.backbone.named_parameters()
               if id(p) in {id(q) for q in parts["to_freeze"] + parts["to_train"]})


def test_pipnet_inference_threshold_and_logits(pipnet):
    proto = torch.zeros(1, 768, 2, 2)
    proto[0, 0, 0, 0], proto[0, 1, 0, 0] = 0.05, 0.6  # prototype 0 below the threshold, prototype 1 above
    pooled, out = pipnet.scores(proto, inference=True)
    assert pooled[0, 0] == 0 and pooled[0, 1] == pytest.approx(0.6)
    w = torch.relu(pipnet.classification.weight)
    torch.testing.assert_close(out, (0.6 * w[:, 1])[None])
    torch.testing.assert_close(pipnet.to_logits(out), torch.log1p(out ** 2))
    _, out_train = pipnet.scores(proto, inference=False)  # no threshold while training
    assert (out_train > out).all()
    assert INFERENCE_THRESHOLD == 0.1


def test_pipnet_explanation_max_pools_to_class_evidence(pipnet):
    x = torch.randn(2, 3, 224, 224)
    target = torch.tensor([0, 3])
    with torch.no_grad():
        proto = pipnet.prototypes(x)
        pooled = proto.amax((2, 3))
        e = pipnet.explain(x, target)
    assert e.shape == (2, 26, 26) and (e >= 0).all()
    # each location's evidence is bounded by the class score of the (thresholded) pooled presences
    w = torch.relu(pipnet.classification.weight)[target] * (pooled >= INFERENCE_THRESHOLD)
    assert (e.flatten(1).amax(1) <= (w * pooled).sum(1) + 1e-5).all()


def test_pipnet_losses_match_official_formulas():
    torch.manual_seed(1)
    proto = torch.randn(4, 5, 3, 3).softmax(1)  # [view1 (2); view2 (2)]
    pooled = proto.amax((2, 3))
    align, tanh = pipnet_losses(proto, pooled)
    e1 = proto[:2].permute(0, 2, 3, 1).reshape(-1, 5)
    e2 = proto[2:].permute(0, 2, 3, 1).reshape(-1, 5)
    ref_align = (-(torch.log((e1 * e2).sum(1) + 1e-12)).mean() * 2) / 2
    ref_tanh = -(torch.log(torch.tanh(pooled[:2].sum(0)) + 1e-8).mean()
                 + torch.log(torch.tanh(pooled[2:].sum(0)) + 1e-8).mean()) / 2
    torch.testing.assert_close(align, ref_align)
    torch.testing.assert_close(tanh, ref_tanh)
    # identical views align perfectly only when presences are one-hot
    one_hot = F.one_hot(torch.arange(9) % 5, 5).float().T.reshape(1, 5, 3, 3).repeat(2, 1, 1, 1)
    a, _ = pipnet_losses(one_hot, one_hot.amax((2, 3)))
    assert float(a) == pytest.approx(0.0, abs=1e-6)


def test_bcos_bce_uniform_off_labels_and_masking():
    logits = torch.randn(6, 4)
    y = torch.tensor([0, 1, 2, 3, -1, 1])
    log_prior = torch.log(torch.tensor([0.4, 0.3, 0.2, 0.1]))
    got = class_loss(logits, y, LossConfig(objective="bcos_bce"), log_prior, None)
    keep = y >= 0
    t = torch.full((6, 4), 0.25)
    t[torch.arange(6), y.clamp_min(0)] = 1.0
    per = F.binary_cross_entropy_with_logits(logits + log_prior, t, reduction="none").mean(1)
    torch.testing.assert_close(got, per[keep].mean())


def test_pair_views_share_geometry_but_not_colour():
    torch.manual_seed(0)
    img = (torch.rand(2, 3, 256, 256) * 255).to(torch.uint8)
    masks = torch.zeros(2, 256, 256, dtype=torch.uint8)
    cfg = AugConfig()
    x1, x2 = prepare_pair(img, masks, cfg, torch.Generator().manual_seed(0), shift_px=0)
    assert x1.shape == x2.shape == (2, 3, 224, 224)
    assert not torch.allclose(x1, x2)  # independent photometric jitter
    # without colour jitter, the two views are pixel-identical (shared crop / rotation / flip)
    flat = AugConfig(brightness=0.0, contrast=0.0, saturation=0.0, channel_gain=0.0)
    y1, y2 = prepare_pair(img, masks, flat, torch.Generator().manual_seed(0), shift_px=0)
    torch.testing.assert_close(y1, y2, atol=1e-3, rtol=0)  # grid round trip; 1/255 of a pixel step is 0.017
    # and they equal the standard training view drawn with the same generator state
    ref, _, _ = prepare(img, masks, True, flat, torch.Generator().manual_seed(0))
    torch.testing.assert_close(y1, ref, atol=1e-3, rtol=0)  # grid round trip; 1/255 of a pixel step is 0.017


def test_methods_for_routes_intrinsic_and_skips_feature_taps():
    class M:
        def __init__(self, kind):
            self.kind = kind
    requested = ["gradcam_post", "integrated_gradients", "rise"]
    assert set(requested) <= set(METHODS)
    for kind in ("bcos", "pipnet"):
        got = methods_for(M(kind), requested)
        assert kind in got and not set(got) & NEEDS_BACKBONE_TAPS
    assert "scope" in methods_for(M("scope"), requested)
    assert methods_for(M("blackbox"), requested) == requested
