"""Training objectives for the black-box, SCOPE and CBM models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.data.schema import CONCEPT_INDEX, ISIC18_ATTR_TO_CONCEPT, ISIC18_ATTRIBUTES, MASK_BIT_LESION, MASK_BIT_PRIOR


@dataclass
class LossConfig:
    objective: str = "balanced_softmax"   # balanced_softmax | ce | weighted_ce | bcos_bce
    label_smoothing: float = 0.0
    concept: float = 0.5                  # image-level concept BCE
    concept_pixel: float = 0.5            # ISIC 2018 attribute-mask BCE on concept maps
    align: float = 0.1                    # explanation mass outside the dilated lesion
    align_margin_px: int = 16
    artifact: float = 0.2                 # explanation mass on synthetic artifacts
    sparsity: float = 1e-4                # L1 on W
    residual_l1: float = 1e-3             # L1 on V
    residual_logit: float = 0.0           # L1 on the class-centred residual logits (mean_p U) V^T
    concept_path: float = 0.0             # class loss on the concept-only logits (mean_p A) W^T + b


def _masked_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted mean that is 0 when all weights are 0. Sync-free (no .any() / boolean indexing)."""
    weight = weight.float()
    return (values * weight).sum() / weight.sum().clamp_min(1e-6)


def class_loss(logits: torch.Tensor, y: torch.Tensor, cfg: LossConfig, log_prior: torch.Tensor | None,
               weights: torch.Tensor | None) -> torch.Tensor:
    """Cross-entropy over labelled rows (y >= 0); rows with y = -1 (concept-only data) are ignored."""
    keep = y >= 0
    target = y.clamp_min(0)
    logits = logits.float()
    if cfg.objective == "balanced_softmax":
        per = F.cross_entropy(logits + log_prior, target, reduction="none", label_smoothing=cfg.label_smoothing)
        return _masked_mean(per, keep)
    if cfg.objective == "bcos_bce":
        # official B-cos recipe: BCE with off-label targets 1/C; logit adjustment (Menon et al.) for imbalance
        c = logits.shape[1]
        t = torch.full_like(logits, 1.0 / c).scatter_(1, target[:, None], 1.0)
        per = F.binary_cross_entropy_with_logits(logits + log_prior, t, reduction="none").mean(1)
        return _masked_mean(per, keep)
    if cfg.objective == "weighted_ce":
        per = F.cross_entropy(logits, target, weight=weights, reduction="none", label_smoothing=cfg.label_smoothing)
        return (per * keep).sum() / (weights[target] * keep).sum().clamp_min(1e-6)
    per = F.cross_entropy(logits, target, reduction="none", label_smoothing=cfg.label_smoothing)
    return _masked_mean(per, keep)


def concept_loss(concept_logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(concept_logits.float(), target.float(), reduction="none")
    return _masked_mean(bce, weight)


def pixel_concept_loss(concept_maps: torch.Tensor, mask_bits: torch.Tensor, has_attr: torch.Tensor,
                       size: int = 56) -> torch.Tensor:
    """BCE between upsampled concept logit maps and ISIC 2018 attribute masks (max-pooled to ``size``),
    averaged over images that have attribute masks."""
    losses = []
    for attribute, bit in ISIC18_ATTRIBUTES.items():
        k = CONCEPT_INDEX[ISIC18_ATTR_TO_CONCEPT[attribute]]
        target = ((mask_bits >> bit) & 1).float()[:, None]
        target = F.adaptive_max_pool2d(target, size)[:, 0]
        logit = F.interpolate(concept_maps[:, k:k + 1].float(), size=(size, size), mode="bilinear",
                              align_corners=False)[:, 0]
        losses.append(F.binary_cross_entropy_with_logits(logit, target, reduction="none").mean((1, 2)))
    return _masked_mean(torch.stack(losses, 1).mean(1), has_attr)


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
    if cfg.align > 0 or cfg.artifact > 0:
        e = model.explanation(out, y.clamp_min(0))
        if cfg.align > 0:
            support, avail = lesion_support(mask_bits, cfg.align_margin_px)
            terms["align"] = _masked_mean(outside_mass(e, 1 - support), labelled & avail)
        if cfg.artifact > 0:
            terms["artifact"] = _masked_mean(outside_mass(e, art), labelled & art.flatten(1).any(1))
    terms["sparsity"] = model.W.abs().mean()
    terms["residual_l1"] = model.v.abs().mean() if model.v is not None else zero
    if model.v is not None:
        # L1 on V alone is not scale-free: U can grow while V shrinks. The residual logits r = (mean_p U) V^T
        # are invariant to that trade, and centring over classes drops the part softmax ignores, so the
        # penalty acts only on how far the residual moves the decision.
        r = out.evidence[:, model.k:].float().mean((2, 3)) @ model.v.T
        terms["residual_logit"] = _masked_mean((r - r.mean(1, keepdim=True)).abs().mean(1), labelled)
    else:
        terms["residual_logit"] = zero
    return terms
