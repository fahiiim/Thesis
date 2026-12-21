"""B-cos ViT baseline: the official B-cos v2 ViT-c-B (conv stem + 11 B-cos encoders, ImageNet weights from
github.com/B-cos/B-cos-v2 via the ``bcos`` package), fine-tuned with its own recipe.

Faithful to the official ``vit_final`` ImageNet configuration:
  * input is the 6-channel encoding [x, 1 - x] with x in [0, 1] (no mean/std normalisation): the shared
    pipeline's normalised tensors are mapped back to [0, 1] here, so augmentation stays identical across models;
  * B = 2, max_out = 1 B-cos layers, no biases, ``LogitLayer`` bias log(1 / (C - 1));
  * binary cross-entropy with uniform off-labels (``loss.objective: bcos_bce``), no weight decay.
The explanation is the model's dynamic linear map: with the dynamic weights detached (``explanation_mode``),
the contribution map is sum_c W_y(x)_c * x_c per pixel. Unlike SCOPE it is not exactly complete: the
fixed sinusoidal positional embedding enters as an input-independent term that W(x)^T x does not attribute
(measured gap ~5-10% of logit_y - logit_bias on random inputs).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.data.schema import MEAN, STD
from src.models.scope import Output


class _ParamView:
    """Parameters of some submodules, without registering them twice (keeps state_dict keys unique)."""

    def __init__(self, modules: list[nn.Module]) -> None:
        self.modules = modules

    def parameters(self):
        for m in self.modules:
            yield from m.parameters()


class BcosViT(nn.Module):
    kind = "bcos"

    @property
    def backbone(self) -> _ParamView:
        """Everything but the classifier (``linear_head``): used for the backbone learning rate."""
        vit = self.net[0]
        return _ParamView([vit.to_patch_embedding, vit.transformer])

    def __init__(self, num_classes: int, pretrained: bool = True, arch: str = "vitc_b_patch1_14") -> None:
        super().__init__()
        from bcos.models import pretrained as bcos_pretrained
        from bcos.modules.bcoslinear import BcosLinear

        net = getattr(bcos_pretrained, arch)(pretrained=pretrained)  # BcosSequential(SimpleViT, LogitLayer)
        vit, logit_layer = net[0], net[1]
        old = vit.linear_head.linear
        vit.linear_head.linear = BcosLinear(old.in_features, num_classes, b=old.b, max_out=old.max_out)
        logit_layer.logit_bias = math.log(1 / (num_classes - 1))
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised RGB (pipeline convention) -> B-cos input [x, 1 - x] in [0, 1]."""
        x01 = (x * self.std + self.mean).clamp(0, 1)
        return torch.cat([x01, 1 - x01], dim=1)

    def forward_all(self, x: torch.Tensor) -> Output:
        logits = self.net(self.encode(x))
        return Output(logits, logits.new_zeros(x.shape[0], 1, 1, 1))  # no feature grid: CAM methods do not apply

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits

    def compile_regions(self) -> list[nn.Module]:
        """Per-encoder regional compilation (all encoders share one graph) plus the conv stem."""
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        vit = self.net[0]
        regions = [vit.to_patch_embedding, *vit.transformer.children()]
        for module in regions:
            module.compile(dynamic=False)
        return regions

    def contributions(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Dynamic-linear contribution map (B, H, W): sum over the 6 input channels of W_y(x) * x."""
        from bcos.common import explanation_mode

        with explanation_mode(self.net), torch.enable_grad():
            inp = self.encode(x).detach().requires_grad_(True)
            logit = self.net(inp).gather(1, target[:, None]).sum()
            (grad,) = torch.autograd.grad(logit, inp)
        return (grad * inp).sum(1).detach()
