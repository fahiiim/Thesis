"""Compiled vs eager gradient parity for the training backbones (GPU only; set RUN_GPU_TESTS=1).

Whole-backbone ``torch.compile`` of Swin V2-B produced corrupted train-mode gradients with torch 2.11
(stage 1-2 attention gradients 10^3-10^6 x too large) while every forward pass matched eager, so a run
trained silently at chance level. ``compile_blocks`` compiles block by block; this test pins that down.

With ``fallback_random`` compiled random ops draw from the same generator as eager, so stochastic depth
uses identical masks and train-mode gradients can be compared exactly (up to bf16 rounding).
"""

from __future__ import annotations

import copy
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("RUN_GPU_TESTS")),
                                reason="GPU test: set RUN_GPU_TESTS=1")


def _grads(net, x, y):
    net.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feats = net(x).float().mean(dim=(2, 3))
    torch.nn.functional.cross_entropy(feats[:, :7] * 10, y).backward()
    return {k: p.grad.float().clone() for k, p in net.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("name", ["swinv2_b", "convnext_b"])
def test_block_compiled_train_gradients_match_eager(name):
    import src.training.common  # noqa: F401  (C compiler + caches)
    import torch._inductor.config as inductor_config

    from src.models.backbones import ConvNeXtB, SwinV2B, compile_blocks

    inductor_config.fallback_random = True
    try:
        torch.manual_seed(0)
        eager = (SwinV2B if name == "swinv2_b" else ConvNeXtB)(pretrained=True).cuda().train()
        eager = eager.to(memory_format=torch.channels_last)
        comp = copy.deepcopy(eager)
        compile_blocks(comp)
        x = torch.randn(8, 3, 224, 224, device="cuda").contiguous(memory_format=torch.channels_last)
        y = torch.arange(8, device="cuda") % 7
        torch.manual_seed(1)
        ge = _grads(eager, x, y)
        torch.manual_seed(1)
        gc = _grads(comp, x, y)
    finally:
        inductor_config.fallback_random = False
    assert ge.keys() == gc.keys()
    flat = lambda g: torch.cat([v.flatten() for v in g.values()])  # noqa: E731
    assert torch.nn.functional.cosine_similarity(flat(ge), flat(gc), dim=0) > 0.98
    for k in ge:  # no tensor may blow up, the failure this test exists for
        ratio = gc[k].norm() / ge[k].norm().clamp_min(1e-12)
        assert 0.5 < ratio < 2.0 or ge[k].norm() < 1e-6, (k, float(ratio))
