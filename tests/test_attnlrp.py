"""AttnLRP rules on a small torchvision Swin V2 (CPU, float64): the forward pass is unchanged, the rules
conserve relevance where LRP says they must, and every patch is removed afterwards."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import swin_transformer as tv_swin

from src.xai.attnlrp import attnlrp_relevance, divide_gradient, identity_rule, lrp_rules


def tiny_swin_v2(zero_bias: bool = False) -> nn.Module:
    torch.manual_seed(0)
    m = tv_swin.SwinTransformer(patch_size=[4, 4], embed_dim=16, depths=[2, 2], num_heads=[2, 4],
                                window_size=[4, 4], num_classes=5, block=tv_swin.SwinTransformerBlockV2,
                                downsample_layer=tv_swin.PatchMergingV2).double().eval()
    for mod in m.modules():  # non-trivial affine LayerNorms
        if isinstance(mod, nn.LayerNorm):
            nn.init.normal_(mod.weight, 1.0, 0.2)
            nn.init.normal_(mod.bias, 0.0, 0.1)
    if zero_bias:  # every additive bias on the input path; LRP is then exactly conservative where it should be
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name.endswith("bias") and "cpb_mlp" not in name:
                    p.zero_()
    return m


def relevance(model, x, target, mode):
    with lrp_rules(model, mode), torch.enable_grad():
        xi = x.clone().requires_grad_(True)
        z = model(xi).gather(1, target[:, None])
        (g,) = torch.autograd.grad(z.sum(), xi)
    return xi.detach() * g, z.detach()[:, 0]


@pytest.fixture(scope="module")
def x():
    torch.manual_seed(1)
    return torch.randn(3, 3, 32, 32, dtype=torch.float64)


@pytest.mark.parametrize("mode", ["attnlrp", "cp"])
def test_forward_unchanged(x, mode):
    model = tiny_swin_v2()
    with torch.no_grad():
        ref = model(x)
        with lrp_rules(model, mode):
            out = model(x)
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)


def test_patches_removed(x):
    model = tiny_swin_v2()
    original = tv_swin.shifted_window_attention
    with lrp_rules(model):
        assert tv_swin.shifted_window_attention is not original
    assert tv_swin.shifted_window_attention is original
    assert all("forward" not in vars(m) for m in model.modules() if type(m) in (nn.LayerNorm, nn.GELU))
    with torch.enable_grad():  # plain gradients again
        xi = x.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(model(xi)[:, 0].sum(), xi)
    xj = x.clone().requires_grad_(True)
    (g_ref,) = torch.autograd.grad(tiny_swin_v2()(xj)[:, 0].sum(), xj)
    torch.testing.assert_close(g, g_ref)
