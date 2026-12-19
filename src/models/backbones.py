"""Backbones that return a post-normalisation spatial feature grid (B, C, h, w).

Every backbone exposes the same taps for attribution methods:
    ``final_norm``  module whose output is the post-norm grid (post-LayerNorm Grad-CAM, SCOPE)
    ``prenorm``     module whose output feeds that norm (pre-norm Grad-CAM, LayerNorm audit)
    ``stage3``      intermediate stage used by Swin-TCAM style LayerCAM
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SwinV2B(nn.Module):
    """torchvision Swin V2-B; final grid 7x7x1024 at 224 px."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import Swin_V2_B_Weights, swin_v2_b

        net = swin_v2_b(weights=Swin_V2_B_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.norm = net.features, net.norm
        self.num_features = net.head.in_features

    @property
    def final_norm(self) -> nn.Module:
        return self.norm

    @property
    def prenorm(self) -> nn.Module:
        return self.features[7]

    @property
    def stage3(self) -> nn.Module:
        return self.features[5]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.features(x)).permute(0, 3, 1, 2)  # (B, C, h, w)


class ConvNeXtB(nn.Module):
    """torchvision ConvNeXt-B; its classifier LayerNorm2d is moved in front of the head."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Base_Weights, convnext_base

        net = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features
        ln = net.classifier[0]
        self.norm = LayerNorm2d(ln.normalized_shape, eps=ln.eps)
        self.norm.load_state_dict(ln.state_dict())
        self.num_features = ln.normalized_shape[0]

    @property
    def final_norm(self) -> nn.Module:
        return self.norm

    @property
    def prenorm(self) -> nn.Module:
        return self.features[7]

    @property
    def stage3(self) -> nn.Module:
        return self.features[5]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.features(x))


class DINOv2ViTB(nn.Module):
    """timm DINOv2 ViT-B/14 at 224 px (16x16 patch grid). Optional Phase 8 backbone."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.net = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=pretrained, img_size=224,
                                     num_classes=0)
        self.num_features = self.net.num_features
        self.prefix = getattr(self.net, "num_prefix_tokens", 1)

    @property
    def final_norm(self) -> nn.Module:
        return self.net.norm

    @property
    def prenorm(self) -> nn.Module:
        return self.net.blocks[-1]

    @property
    def stage3(self) -> nn.Module:
        return self.net.blocks[8]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.net.forward_features(x)[:, self.prefix:]
        side = int(tokens.shape[1] ** 0.5)
        return tokens.transpose(1, 2).reshape(x.shape[0], -1, side, side)


BACKBONES = {"swinv2_b": SwinV2B, "convnext_b": ConvNeXtB, "dinov2_vitb14": DINOv2ViTB}


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone {name}; choose from {sorted(BACKBONES)}")
    return BACKBONES[name](pretrained=pretrained)


def backbone_param_groups(backbone: nn.Module) -> list[nn.Parameter]:
    return [p for p in backbone.parameters() if p.requires_grad]
