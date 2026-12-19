"""Per-image metric families for the Phase 6 XAI suite.

Localization (needs a lesion mask): area-matched IoU, saliency AUPRC, energy-in-mask, pointing.
Faithfulness: MoRF/LeRF patch flipping (SRG) with blur and mean replacement on the anchoring grid
(16 px) and an off-grid probe (28 px); ROAD-style noisy linear imputation.
Concepts: concept-map IoU against ISIC 2018 attribute masks (SCOPE).
Robustness: max-sensitivity under small input noise.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import trapezoid

from src.evaluation.rigor import area_matched_iou, patch_flipping, pointing_hit_tie_aware, saliency_auprc


def localization(attr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if mask.sum() == 0:
        return {}
    pos = np.clip(attr, 0, None)
    return {"am_iou": area_matched_iou(attr, mask), "auprc": saliency_auprc(attr, mask),
            "energy_in_mask": float(pos[mask > 0].sum() / max(pos.sum(), 1e-12)),
            "pointing": pointing_hit_tie_aware(attr, mask)}


def faithfulness(model, x1: torch.Tensor, maps: dict[str, np.ndarray], target: int,
                 grids=(16, 28), baselines=("blur", "mean"), steps: int = 14) -> dict[str, dict[str, float]]:
    """One image (1,3,H,W), many maps. A grid that does not divide H (28 px at 224) perturbs only
    the largest top-left region it tiles (196 px); the rest of the image stays intact."""
    out: dict[str, dict[str, float]] = {name: {} for name in maps}
    h = x1.shape[-1]
    for patch in grids:
        usable = (h // patch) * patch
        for base in baselines:
            if usable == h:
                res = patch_flipping(model, x1, maps, target, patch=patch, steps=steps, baseline=base)
            else:
                res = _flip_cropped(model, x1, maps, target, patch, usable, steps, base)
            for name, r in res.items():
                for key, val in r.items():
                    out[name][f"{key}_{base}_p{patch}"] = val
    return out


@torch.no_grad()
def _flip_cropped(model, x, maps, target, patch, usable, steps, base_kind):
    """Patch flipping restricted to the top-left usable region (grid not dividing the image)."""
    from src.evaluation.rigor import _baseline

    dev = x.device
    g = usable // patch
    base = _baseline(x, base_kind)
    res = {}
    xs = np.linspace(0, 1, steps + 1)
    for name, m in maps.items():
        means = m[:usable, :usable].reshape(g, patch, g, patch).mean((1, 3)).ravel()
        order = np.argsort(-means, kind="stable")
        curves = []
        for ordering in (order, order[::-1]):
            inputs = []
            for st in range(steps + 1):
                k = round(st * g * g / steps)
                keep = np.ones(g * g, bool)
                keep[ordering[:k]] = False
                mk = torch.ones(1, 1, x.shape[-2], x.shape[-1], device=dev)
                small = torch.from_numpy(keep.reshape(1, 1, g, g).astype(np.float32)).to(dev)
                mk[..., :usable, :usable] = F.interpolate(small, size=(usable, usable), mode="nearest")
                inputs.append(torch.where(mk.bool(), x, base))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                logits = model(torch.cat(inputs)).float()
            own = F.one_hot(torch.tensor([target], device=dev), logits.shape[1]).bool().expand_as(logits)
            s = (logits[:, target] - torch.logsumexp(logits.masked_fill(own, float("-inf")), 1)).cpu().numpy()
            curves.append(float(trapezoid(s - s[0], xs)))
        res[name] = {"morf_auc": curves[0], "lerf_auc": curves[1], "srg": curves[1] - curves[0]}
    return res


@torch.no_grad()
def road(model, x1: torch.Tensor, maps: dict[str, np.ndarray], target: int, fractions=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
         seed: int = 0) -> dict[str, dict[str, float]]:
    """ROAD (Rong et al., ICML 2022) with noisy linear imputation approximated by iterative
    neighbour averaging + Gaussian noise. Reports MoRF/LeRF AUC and their gap (higher = more faithful)."""
    h, w = x1.shape[-2:]
    gen = torch.Generator(x1.device).manual_seed(seed)
    out = {}
    kernel = torch.tensor([[0.0, 1, 0], [1, 0, 1], [0, 1, 0]], device=x1.device)[None, None].repeat(3, 1, 1, 1) / 4
    for name, m in maps.items():
        flat = torch.from_numpy(m.ravel().astype(np.float32)).to(x1.device)
        order = torch.argsort(flat, descending=True, stable=True)
        scores = {}
        for tag, ordering in (("morf", order), ("lerf", order.flip(0))):
            inputs = []
            for f in fractions:
                remove = torch.zeros(h * w, dtype=torch.bool, device=x1.device)
                remove[ordering[: int(f * h * w)]] = True
                rm = remove.view(1, 1, h, w).float()
                xi = x1 * (1 - rm)
                for _ in range(20):  # diffuse known neighbours into removed pixels
                    xi = torch.where(rm.bool(), F.conv2d(F.pad(xi, (1, 1, 1, 1), mode="replicate"), kernel, groups=3), x1)
                xi = xi + rm * 0.05 * torch.randn(xi.shape, generator=gen, device=x1.device)
                inputs.append(xi)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x1.is_cuda):
                probs = model(torch.cat(inputs)).float().softmax(1)[:, target].cpu().numpy()
            scores[tag] = float(trapezoid(probs, fractions) / (fractions[-1] - fractions[0]))
        out[name] = {"road_morf": scores["morf"], "road_lerf": scores["lerf"], "road_gap": scores["lerf"] - scores["morf"]}
    return out


def concept_iou(concept_map: np.ndarray, mask: np.ndarray) -> float:
    return area_matched_iou(concept_map, mask) if mask.sum() > 0 else float("nan")


def max_sensitivity(explain, x: torch.Tensor, target: torch.Tensor, radius: float = 0.02, samples: int = 8,
                    seed: int = 0) -> np.ndarray:
    """max over noisy inputs of ||E(x+e) - E(x)|| / ||E(x)|| (Yeh et al., 2019), per image."""
    gen = torch.Generator(x.device).manual_seed(seed)
    base = explain(x, target)
    worst = torch.zeros(x.shape[0], device=x.device)
    for _ in range(samples):
        e = (torch.rand(x.shape, generator=gen, device=x.device) * 2 - 1) * radius * (x.amax() - x.amin())
        diff = (explain(x + e, target) - base).flatten(1).norm(dim=1) / base.flatten(1).norm(dim=1).clamp_min(1e-12)
        worst = torch.maximum(worst, diff)
    return worst.cpu().numpy()
