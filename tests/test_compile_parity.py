"""Compiled vs eager gradient parity for the training backbones (GPU only; set RUN_GPU_TESTS=1).

Whole-backbone ``torch.compile`` of Swin V2-B produced corrupted train-mode gradients with torch 2.11
(stage 1-2 attention gradients 10^3-10^6 x too large) while every forward pass matched eager, so a run
trained silently at chance level. ``compile_blocks`` compiles block by block; this test pins that down.

With ``fallback_random`` compiled random ops draw from the same generator as eager, so stochastic depth
uses identical masks and train-mode gradients can be compared exactly.

The reference is eager **fp32**, not eager bf16: Swin V2's cosine attention makes eager bf16 gradients
noisy (cosine 0.91 to fp32, ``logit_scale`` gradient off by 4.7x on 2026-12-22), so comparing two bf16
runs fails even though the compiled path is exact. Two checks:

1. fp32 compiled == fp32 eager (exact up to kernel rounding; stochastic depth on).
2. bf16 compiled (the training path) stays close to the fp32 truth, with no tensor blowing up.
"""

from __future__ import annotations

import copy
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("RUN_GPU_TESTS")),
                                reason="GPU test: set RUN_GPU_TESTS=1")


def _grads(net, x, y, bf16):
    net.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        feats = net(x).float().mean(dim=(2, 3))
    torch.nn.functional.cross_entropy(feats[:, :7] * 10, y).backward()
    return {k: p.grad.float().clone() for k, p in net.named_parameters() if p.grad is not None}


def _check(ref, got, min_cos, lo, hi):
    assert ref.keys() == got.keys()
    flat = lambda g: torch.cat([v.flatten() for v in g.values()])  # noqa: E731
    cos = torch.nn.functional.cosine_similarity(flat(ref), flat(got), dim=0)
    assert cos > min_cos, float(cos)
    for k in ref:  # no tensor may blow up, the failure this test exists for
        ratio = got[k].norm() / ref[k].norm().clamp_min(1e-12)
        assert lo < ratio < hi or ref[k].norm() < 1e-6, (k, float(ratio))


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

        def run(net, bf16):
            torch.manual_seed(1)  # same stochastic-depth masks in every run
            return _grads(net, x, y, bf16)

        ref = run(eager, bf16=False)
        comp32 = run(comp, bf16=False)
        comp16 = run(comp, bf16=True)
    finally:
        inductor_config.fallback_random = False
    _check(ref, comp32, min_cos=0.999, lo=0.95, hi=1.05)  # 1. exact parity
    _check(ref, comp16, min_cos=0.98, lo=0.5, hi=2.0)     # 2. training precision, no blow-up
