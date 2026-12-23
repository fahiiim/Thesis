"""Classifiers on a shared backbone: black-box, SCOPE (interpretable by design) and a joint CBM.

SCOPE: Spatial Concept-grounded, Prior-regularised, faithful Explanations.

    a_k(p) = w_k . z_p + c_k                 concept logit map         (K named concepts)
    A_k(p) = softplus(a_k(p))                concept evidence map
    U_j(p) = softplus(v_j . z_p + d_j)       residual evidence map     (J unnamed channels)
    logit_y = sum_k W_yk mean_p A_k(p) + sum_j V_yj mean_p U_j(p) + b_y

The explanation for class y is the map
    E_y(p) = sum_k W_yk A_k(p) + sum_j V_yj U_j(p),   with   mean_p E_y(p) + b_y = logit_y
exactly (Theorem 1). It is computed in the forward pass, so it needs no gradient and is not
affected by the final LayerNorm Jacobian. W >= 0 when ``nonneg_head`` is set.
"""

from __future__ import annotations

import math

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import build_backbone


@dataclass
class Output:
    logits: torch.Tensor                      # (B, Y)
    grid: torch.Tensor                        # (B, C, h, w) post-norm features
    concept_logits: torch.Tensor | None = None  # (B, K) image-level concept presence logits
    concept_maps: torch.Tensor | None = None    # (B, K, h, w) pre-activation a_k(p)
    evidence: torch.Tensor | None = None        # (B, K+J, h, w) A and U maps


class BlackBox(nn.Module):
    kind = "blackbox"

    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.backbone.num_features, num_classes)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)

    def forward_all(self, x: torch.Tensor) -> Output:
        grid = self.backbone(x)
        return Output(self.head(self.drop(grid.mean((2, 3)))), grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits


class SCOPE(nn.Module):
    kind = "scope"

    def __init__(self, backbone: str, num_classes: int, num_concepts: int, residual: int = 32,
                 pretrained: bool = True, nonneg_head: bool = True, lse_r: float = 5.0) -> None:
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained)
        c = self.backbone.num_features
        self.k, self.j = num_concepts, residual
        self.concept = nn.Conv2d(c, num_concepts, 1)
        self.residual = nn.Conv2d(c, residual, 1) if residual > 0 else None
        self.w_raw = nn.Parameter(torch.full((num_classes, num_concepts), -2.0))
        self.v = nn.Parameter(torch.zeros(num_classes, residual)) if residual > 0 else None
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.nonneg_head = nonneg_head
        self.lse_r = lse_r
        nn.init.normal_(self.concept.weight, std=0.01)
        nn.init.constant_(self.concept.bias, -2.0)
        if self.residual is not None:
            nn.init.normal_(self.residual.weight, std=0.01)
            nn.init.zeros_(self.residual.bias)
            nn.init.normal_(self.v, std=0.01)

    def additive_head(self) -> list[nn.Parameter]:
        """The few weights that map pooled evidence to logits (W, V, b). They get their own, larger learning
        rate (``optim.lr_additive``): at the shared head lr (3e-4) Adam moved W by < 0.1 in 20 epochs while
        the 32x1024 residual conv took over the decision (2026-12-23)."""
        return [self.w_raw, self.bias] + ([self.v] if self.v is not None else [])

    @property
    def W(self) -> torch.Tensor:  # noqa: N802
        return F.softplus(self.w_raw) if self.nonneg_head else self.w_raw

    def head_matrix(self) -> torch.Tensor:
        """(Y, K+J) linear map from pooled evidence to logits."""
        return torch.cat([self.W, self.v], 1) if self.v is not None else self.W

    def forward_all(self, x: torch.Tensor) -> Output:
        grid = self.backbone(x)
        # The interpretable head runs in float32 even under autocast, so the
        # explanation identity holds to float32 precision.
        with torch.autocast(device_type=grid.device.type, enabled=False):
            g32 = grid.float()
            a = self.concept(g32)                               # (B, K, h, w)
            maps = [F.softplus(a)]
            if self.residual is not None:
                maps.append(F.softplus(self.residual(g32)))
            evidence = torch.cat(maps, 1)                       # (B, K+J, h, w)
            logits = evidence.mean((2, 3)) @ self.head_matrix().T + self.bias
            flat = a.flatten(2)
            # log(h*w) as a Python constant: a host tensor here would be a CPU->GPU copy, illegal in a CUDA graph
            concept_logits = (torch.logsumexp(self.lse_r * flat, -1) - math.log(flat.shape[-1])) / self.lse_r
        return Output(logits, grid, concept_logits, a, evidence)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits

    def concept_logits_only(self, out: Output) -> torch.Tensor:
        """Logits from the named concepts alone, (mean_p A) W^T + b: (B, Y). Trained by ``loss.concept_path``
        so the concept path is as predictive as it can be on its own; the residual then has to earn its share."""
        return out.evidence[:, :self.k].float().mean((2, 3)) @ self.W.T + self.bias

    def explanation(self, out: Output, target: torch.Tensor) -> torch.Tensor:
        """E_y(p) for the given class per sample: (B, h, w). mean_p E + b_y == logit_y."""
        h = self.head_matrix()[target]                          # (B, K+J)
        return torch.einsum("bm,bmhw->bhw", h, out.evidence)

    def concept_contributions(self, out: Output, target: torch.Tensor) -> torch.Tensor:
        """Per-concept share of the logit: (B, K+J) = W_yk * mean_p A_k."""
        return self.head_matrix()[target] * out.evidence.mean((2, 3))

    def residual_share(self, out: Output, target: torch.Tensor) -> torch.Tensor:
        contrib = self.concept_contributions(out, target).abs()
        return contrib[:, self.k:].sum(1) / contrib.sum(1).clamp_min(1e-8)

    def decision_residual_share(self, out: Output, target: torch.Tensor) -> torch.Tensor:
        """Residual share of the class-centred contributions: (B,). Evidence that adds the same amount to
        every class cannot change the softmax, so it is removed before the shares are taken."""
        contrib = self.head_matrix()[None] * out.evidence.mean((2, 3))[:, None]    # (B, Y, K+J)
        centred = (contrib - contrib.mean(1, keepdim=True))[torch.arange(len(target)), target].abs()
        return centred[:, self.k:].sum(1) / centred.sum(1).clamp_min(1e-8)


class JointCBM(nn.Module):
    """Concept bottleneck model (Koh et al., 2020), joint training: pooled features -> concepts -> class."""

    kind = "cbm"

    def __init__(self, backbone: str, num_classes: int, num_concepts: int, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained)
        self.concept = nn.Linear(self.backbone.num_features, num_concepts)
        self.head = nn.Linear(num_concepts, num_classes)

    def additive_head(self) -> list[nn.Parameter]:
        """Concept -> class layer; same learning-rate treatment as SCOPE's W (see SCOPE.additive_head)."""
        return list(self.head.parameters())

    def forward_all(self, x: torch.Tensor) -> Output:
        grid = self.backbone(x)
        with torch.autocast(device_type=grid.device.type, enabled=False):
            c = self.concept(grid.float().mean((2, 3)))
            return Output(self.head(torch.sigmoid(c)), grid, concept_logits=c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x).logits


def build_model(cfg: dict, num_classes: int, num_concepts: int) -> nn.Module:
    kind, backbone = cfg["type"], cfg["backbone"]
    pretrained = cfg.get("pretrained", True)
    if kind == "blackbox":
        return BlackBox(backbone, num_classes, pretrained, cfg.get("dropout", 0.2))
    if kind == "scope":
        return SCOPE(backbone, num_classes, num_concepts, cfg.get("residual", 32), pretrained,
                     cfg.get("nonneg_head", True), cfg.get("lse_r", 5.0))
    if kind == "cbm":
        return JointCBM(backbone, num_classes, num_concepts, pretrained)
    if kind == "pipnet":
        from src.models.pipnet import PIPNet  # local import: pipnet imports Output from this module

        return PIPNet(num_classes, pretrained, cfg.get("arch", "convnext_tiny_26"))
    if kind == "bcos":
        from src.models.bcos_vit import BcosViT  # local import: bcos_vit imports Output from this module

        return BcosViT(num_classes, pretrained, cfg.get("arch", "vitc_b_patch1_14"))
    raise ValueError(f"Unknown model type {kind}.")
