"""PIP-Net (Nauta et al., CVPR 2023), re-implemented from the official code (github.com/M-Nauta/PIPNet, commit
12c4da7) for this pipeline's data format.

Architecture as in the official ``convnext_tiny_26`` setting:
- An ImageNet ConvNeXt-Tiny whose stride-2 downsampling convolutions with more than 100 input channels get
  stride 1, so stages 3-4 keep a 26 x 26 grid. Its classifier (final LayerNorm + Linear) is removed.
- A softmax over the 768 channels at every location: each channel is one prototype, and the prototype
  presences at a location sum to 1.
- A global max-pool gives one presence score per prototype.
- A non-negative linear layer without bias maps those scores to classes. Its weights are initialised from
  N(1, 0.1), and the output passes through a fixed normalisation exponent of 2.

The official loss feeds ``log1p(out ** 2)`` to the softmax. That quantity is exposed here as ``logits``. It is
monotone in ``out``, so predictions are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.models.scope import Output

INFERENCE_THRESHOLD = 0.1  # official: presences <= 0.1 are ignored at inference


class NonNegLinear(nn.Module):
    """Official ``NonNegLinear`` without bias: ``x @ relu(W).T``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.normalization_multiplier = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, torch.relu(self.weight))


def _convnext_tiny_features(pretrained: bool, threshold: int) -> nn.Sequential:
    net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    for m in net.features.modules():  # official ``replace_convlayers_convnext``
        if isinstance(m, nn.Conv2d) and m.stride[0] == 2 and m.in_channels > threshold:
            m.stride = tuple(s // 2 for s in m.stride)
    return net.features


class PIPNet(nn.Module):
    kind = "pipnet"

    def __init__(self, num_classes: int, pretrained: bool = True, arch: str = "convnext_tiny_26") -> None:
        super().__init__()
        threshold = {"convnext_tiny_26": 100, "convnext_tiny_13": 300}[arch]
        self.backbone = _convnext_tiny_features(pretrained, threshold)
        self.num_prototypes = [m for m in self.backbone.modules() if isinstance(m, nn.Conv2d)][-1].out_channels
        self.classification = NonNegLinear(self.num_prototypes, num_classes)
        nn.init.normal_(self.classification.weight, mean=1.0, std=0.1)
        nn.init.constant_(self.classification.normalization_multiplier, 2.0)

    # official parameter groups (``get_optimizer_nn``, ConvNeXt branch)
    def param_parts(self) -> dict[str, list[nn.Parameter]]:
        parts = {"backbone": [], "to_freeze": [], "to_train": [], "classifier": [self.classification.weight]}
        for name, p in self.backbone.named_parameters():
            if name.startswith("7.2"):
                parts["to_train"].append(p)
            elif name.startswith(("7", "6")):
                parts["to_freeze"].append(p)
            else:
                parts["backbone"].append(p)
        return parts

    def compile_regions(self) -> list[nn.Module]:
        """Per-block regional compilation, as ``compile_blocks`` does for the other ConvNeXt models."""
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        regions = []
        for stage in self.backbone.children():
            children = list(stage.children()) if isinstance(stage, nn.Sequential) else []
            is_blocks = children and all(type(c).__name__ == "CNBlock" for c in children)
            regions.extend(children if is_blocks else [stage])
        for module in regions:
            module.compile(dynamic=False)
        return regions

    def prototypes(self, x: torch.Tensor) -> torch.Tensor:
        """Prototype presence maps (B, P, h, w); the presences at each location sum to 1."""
        return self.backbone(x).float().softmax(dim=1)  # fp32: presences feed log() in the losses

    def scores(self, proto: torch.Tensor, inference: bool) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = proto.amax(dim=(2, 3))
        if inference:
            pooled = torch.where(pooled < INFERENCE_THRESHOLD, torch.zeros_like(pooled), pooled)
        return pooled, self.classification(pooled)

    def to_logits(self, out: torch.Tensor) -> torch.Tensor:
        return torch.log1p(out.float() ** self.classification.normalization_multiplier)

    def forward_all(self, x: torch.Tensor) -> Output:
        proto = self.prototypes(x)
        _, out = self.scores(proto, inference=not self.training)
        return Output(self.to_logits(out), proto)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits

    def explain(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Class evidence map (B, h, w): sum_p relu(W_yp) * presence_p(location), over prototypes whose pooled
        presence passes the inference threshold. Its max-pooled version is the official per-prototype evidence."""
        proto = self.prototypes(x).float()
        pooled = proto.amax(dim=(2, 3))
        w = torch.relu(self.classification.weight.float())[target] * (pooled >= INFERENCE_THRESHOLD)
        return torch.einsum("bp,bphw->bhw", w, proto)


def align_loss(inputs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return -torch.log(torch.einsum("nc,nc->n", inputs, targets) + eps).mean()


def pipnet_losses(proto: torch.Tensor, pooled: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Official self-supervised terms on a batch made of [view 1; view 2]: patch alignment between the views
    and the tanh loss, which asks every prototype to be present somewhere in the batch."""
    pf1, pf2 = proto.float().chunk(2)
    p1, p2 = pooled.float().chunk(2)
    e1 = pf1.flatten(2).transpose(1, 2).flatten(0, 1)
    e2 = pf2.flatten(2).transpose(1, 2).flatten(0, 1)
    align = (align_loss(e1, e2.detach()) + align_loss(e2, e1.detach())) / 2
    tanh = -(torch.log(torch.tanh(p1.sum(0)) + eps).mean() + torch.log(torch.tanh(p2.sum(0)) + eps).mean()) / 2
    return align, tanh
