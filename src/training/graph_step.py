"""Whole-training-step CUDA graph capture (forward, backward, clipping, optimizer, EMA, accumulators).

Replaying one captured graph per step removes almost all per-step CPU work (Python, Dynamo guards,
kernel launches), so throughput no longer depends on the host CPU clock.

Contract for ``fn``: static shapes; no host synchronisation; learning rates held as device tensors
(fused + capturable AdamW); everything it updates across steps (EMA, accumulators) is mutated in place.
The first ``warmup`` calls run eagerly on a side stream (compilation, cuDNN autotuning, lazy
allocations); the next call is captured and then replayed. Capture does not execute work, so the
captured call is replayed immediately and every call trains on its own batch exactly once.
"""

from __future__ import annotations

from typing import Callable

import torch


class CapturedStep:
    def __init__(self, fn: Callable[..., tuple[torch.Tensor, ...]], warmup: int = 3, enabled: bool = True) -> None:
        self.fn, self.warmup, self.enabled = fn, warmup, enabled
        self.calls = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_in: list[torch.Tensor] = []
        self.static_out: tuple[torch.Tensor, ...] = ()
        self.stream = torch.cuda.Stream() if enabled else None

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if not self.enabled:
            return self.fn(*inputs)
        if self.graph is None and self.calls < self.warmup:
            self.calls += 1
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                out = self.fn(*inputs)
            torch.cuda.current_stream().wait_stream(self.stream)
            return out
        if self.graph is None:
            self.static_in = [t.clone() for t in inputs]  # preserves strides / memory format
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return warm-up blocks so the graph pool does not double the footprint
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.static_out = self.fn(*self.static_in)
        else:
            for dst, src in zip(self.static_in, inputs):
                dst.copy_(src, non_blocking=True)
        self.graph.replay()
        return self.static_out
