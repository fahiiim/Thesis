"""CUDA-graph training step equals the eager step (GPU only; set RUN_GPU_TESTS=1)."""

from __future__ import annotations

import copy
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("RUN_GPU_TESTS")),
                                reason="GPU test: set RUN_GPU_TESTS=1")


def _setup(seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).cuda()
    groups = [{"params": list(net.parameters()), "lr": torch.tensor(1e-2, device="cuda")}]
    opt = torch.optim.AdamW(groups, fused=True, capturable=True)
    return net, opt


def test_captured_steps_match_eager_steps():
    from src.training.common import EMA
    from src.training.graph_step import CapturedStep

    xs = [torch.randn(8, 16, device="cuda") for _ in range(8)]
    ys = [torch.randint(0, 4, (8,), device="cuda") for _ in range(8)]
    results = []
    for enabled in (False, True):
        net, opt = _setup()
        ema = EMA(net, 0.9)
        acc = torch.zeros((), device="cuda")

        def step(x, y):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ema.update(net)
            acc.add_(loss.detach())
            return (loss.detach(),)

        fn = CapturedStep(step, warmup=2, enabled=enabled)
        for k, (x, y) in enumerate(zip(xs, ys)):
            opt.param_groups[0]["lr"].fill_(1e-2 * (k + 1) / 8)  # schedule changes between replays
            fn(x, y)
        torch.cuda.synchronize()
        assert fn.captured == enabled
        results.append(([p.detach().clone() for p in net.parameters()],
                        [p.detach().clone() for p in ema.shadow.parameters()], float(acc)))
    (pe, ee, ae), (pg, eg, ag) = results
    for a, b in zip(pe + ee, pg + eg):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert abs(ae - ag) < 1e-4
