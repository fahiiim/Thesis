"""Fixed-shape compiled model copy for the forward-heavy parts of the XAI benchmark.

Perturbation metrics (deletion/insertion SRG, ROAD) and input-gradient methods (IG, SmoothGrad,
GradientSHAP) only need logits or d logit / d input, never intermediate hooks. They run on a deep copy
whose backbone is compiled with static shapes; every call is padded to a multiple of ``chunk`` so the
compiled graph sees one shape (one graph with grad, one without). Hook-based CAM methods keep the eager
model, where module hooks behave predictably.
"""

from __future__ import annotations

import copy
import dataclasses

import torch
import torch.nn as nn

from src.models.backbones import compile_model
from src.models.scope import Output


class FastModel(nn.Module):
    def __init__(self, model: nn.Module, chunk: int = 64, compile: bool = True) -> None:
        super().__init__()
        self.inner = copy.deepcopy(model).eval()
        for p in self.inner.parameters():
            p.requires_grad_(False)  # input gradients only: skip weight-gradient kernels in backward
        if compile:
            compile_model(self.inner)
        self.chunk = chunk
        self.kind = getattr(model, "kind", "")

    def forward_all(self, x: torch.Tensor) -> Output:
        n, c = x.shape[0], self.chunk
        pad = (-n) % c
        if pad:
            x = torch.cat([x, x[-1:].expand(pad, *x.shape[1:])])
        x = x.contiguous(memory_format=torch.channels_last)
        outs = [self.inner.forward_all(part) for part in x.split(c)]
        fields = {}
        for f in dataclasses.fields(Output):
            vals = [getattr(o, f.name) for o in outs]
            fields[f.name] = None if vals[0] is None else torch.cat(vals)[:n]
        return Output(**fields)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits
