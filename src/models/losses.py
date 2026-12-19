"""Training objectives for the black-box, SCOPE and CBM models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.data.schema import CONCEPT_INDEX, ISIC18_ATTR_TO_CONCEPT, ISIC18_ATTRIBUTES, MASK_BIT_LESION, MASK_BIT_PRIOR


@dataclass
class LossConfig:
    objective: str = "balanced_softmax"   # balanced_softmax | ce | weighted_ce
    label_smoothing: float = 0.0
    concept: float = 0.5                  # image-level concept BCE
    concept_pixel: float = 0.5            # ISIC 2018 attribute-mask BCE on concept maps
    align: float = 0.1                    # explanation mass outside the dilated lesion
    align_margin_px: int = 16
    artifact: float = 0.2                 # explanation mass on synthetic artifacts
    sparsity: float = 1e-4                # L1 on W
    residual_l1: float = 1e-3             # L1 on V


def class_loss(logits: torch.Tensor, y: torch.Tensor, cfg: LossConfig, log_prior: torch.Tensor | None,
               weights: torch.Tensor | None) -> torch.Tensor:
    keep = y >= 0
    if not keep.any():
        return logits.sum() * 0
    logits, y = logits[keep].float(), y[keep]
    if cfg.objective == "balanced_softmax":
        logits = logits + log_prior
        return F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)
    if cfg.objective == "weighted_ce":
        return F.cross_entropy(logits, y, weight=weights, label_smoothing=cfg.label_smoothing)
    return F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)


def concept_loss(concept_logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    if w.sum() <= 0:
        return concept_logits.sum() * 0
    bce = F.binary_cross_entropy_with_logits(concept_logits.float(), target.float(), reduction="none")
    return (bce * w).sum() / w.sum()


def pixel_concept_loss(concept_maps: torch.Tensor, mask_bits: torch.Tensor, has_attr: torch.Tensor,
                       size: int = 56) -> torch.Tensor:
    """BCE between upsampled concept logit maps and ISIC 2018 attribute masks (max-pooled to ``size``)."""
    if not has_attr.any():
        return concept_maps.sum() * 0
    bits = mask_bits[has_attr]
    a = concept_maps[has_attr].float()
    losses = []
    for attribute, bit in ISIC18_ATTRIBUTES.items():
        k = CONCEPT_INDEX[ISIC18_ATTR_TO_CONCEPT[attribute]]
        target = ((bits >> bit) & 1).float()[:, None]
        target = F.adaptive_max_pool2d(target, size)[:, 0]
        logit = F.interpolate(a[:, k:k + 1], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
        losses.append(F.binary_cross_entropy_with_logits(logit, target))
    return torch.stack(losses).mean()


def lesion_support(mask_bits: torch.Tensor, margin_px: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dilated lesion support (B, H, W) float and per-sample availability (GT preferred, else prior)."""
    gt = ((mask_bits >> MASK_BIT_LESION) & 1).float()
    prior = ((mask_bits >> MASK_BIT_PRIOR) & 1).float()
    has_gt = gt.flatten(1).amax(1) > 0
    has_prior = prior.flatten(1).amax(1) > 0
    m = torch.where(has_gt[:, None, None], gt, prior)
    if margin_px > 0:
        m = F.max_pool2d(m[:, None], 2 * margin_px + 1, stride=1, padding=margin_px)[:, 0]
    return m, has_gt | has_prior


def outside_mass(evidence_map: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Fraction of positive explanation mass that falls on ``region`` (area-pooled to the map grid)."""
    pos = F.relu(evidence_map.float())
    frac = F.adaptive_avg_pool2d(region[:, None].float(), pos.shape[-2:])[:, 0]
    return (pos * frac).flatten(1).sum(1) / pos.flatten(1).sum(1).clamp_min(1e-6)


def scope_regularisers(model, out, y: torch.Tensor, mask_bits: torch.Tensor, art: torch.Tensor,
                       cfg: LossConfig) -> dict[str, torch.Tensor]:
    terms: dict[str, torch.Tensor] = {}
    labelled = y >= 0
    zero = out.logits.sum() * 0
    if (cfg.align > 0 or cfg.artifact > 0) and labelled.any():
        e = model.explanation(out, y.clamp_min(0))
        if cfg.align > 0:
            support, avail = lesion_support(mask_bits, cfg.align_margin_px)
            use = labelled & avail
            terms["align"] = outside_mass(e[use], 1 - support[use]).mean() if use.any() else zero
        if cfg.artifact > 0:
            has_art = labelled & art.flatten(1).any(1)
            terms["artifact"] = outside_mass(e[has_art], art[has_art]).mean() if has_art.any() else zero
    terms["sparsity"] = model.W.abs().mean()
    terms["residual_l1"] = model.v.abs().mean() if model.v is not None else zero
    return terms
