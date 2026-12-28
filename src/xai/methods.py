"""Attribution methods under one interface, for any model built by ``src.models.scope.build_model``.

    maps = METHODS[name](model, x, target)   # x: (B,3,H,W) normalised, target: (B,) long -> (B,H,W) in [0,1]

Every model-based method explains the same target score: the class log-odds
s_y = z_y - logsumexp_{k != y} z_k (``class_score`` from ``src.xai.token_cam``), except SCOPE,
whose intrinsic map explains the logit exactly, AttnLRP, which explains the logit as LRP conserves it
(``src.xai.attnlrp``), and RISE/LIME/Score-CAM, which use probabilities as in their original papers. Methods not yet implemented are listed in ``PENDING``.
"""

from __future__ import annotations

import math
import weakref
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from src.xai.token_cam import class_score

PENDING = {
    "attention_rollout": "Phase 8 (DINOv2 only; ill-defined for windowed Swin attention)",
    "chefer": "Phase 8 (DINOv2 only)",
}


def minmax(m: torch.Tensor) -> torch.Tensor:
    flat = m.flatten(1)
    lo, hi = flat.min(1).values[:, None, None], flat.max(1).values[:, None, None]
    return (m - lo) / (hi - lo).clamp_min(1e-12)


def _up(m: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(m[:, None].float(), size=size, mode="bilinear", align_corners=False)[:, 0]


def _to_bchw(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 3:  # ViT tokens (B, prefix + side*side, C)
        n = t.shape[1]
        side = math.isqrt(n)
        prefix = n - side * side
        return t[:, prefix:].transpose(1, 2).reshape(t.shape[0], t.shape[2], side, side)
    if t.shape[1] == t.shape[2] and t.shape[3] != t.shape[1]:  # channels-last (Swin)
        return t.permute(0, 3, 1, 2)
    return t


class _Tap:
    def __init__(self, module) -> None:
        self.act = self.grad = None
        self.h = module.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        out = out[0] if isinstance(out, tuple) else out
        self.act = out
        if out.requires_grad:
            # A weak reference: the hook lives on out's autograd node (C++), invisible to Python's cycle collector, so a
            # strong reference to self (which holds out) leaked the graph and the input gradient on every call
            # (~10 MB per Grad-CAM call at batch 8; found 2026-12-27 when Phase 6 ran out of GPU memory).
            ref = weakref.ref(self)
            out.register_hook(lambda g: setattr(ref(), "grad", g) if ref() is not None else None)

    def remove(self):
        self.h.remove()


def _score(model, x, target, mode="logodds"):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        out = model.forward_all(x)
    return out, class_score(out.logits.float(), target, mode)


def _with_tap(model, x, target, module):
    tap = _Tap(module)
    try:
        with torch.enable_grad():
            xi = x.detach().requires_grad_(True)
            _, s = _score(model, xi, target)
            model.zero_grad(set_to_none=True)
            s.sum().backward()
    finally:
        tap.remove()
    act, grad = _to_bchw(tap.act.detach().float()), _to_bchw(tap.grad.detach().float())
    tap.act = tap.grad = None  # release the activation (and with it the autograd graph) right away
    return act, grad


def gradcam_post(model, x, target):
    a, g = _with_tap(model, x, target, model.backbone.final_norm)
    return minmax(_up(F.relu((a * g.mean((2, 3), keepdim=True)).sum(1)), x.shape[-2:]))


def gradcam_pre(model, x, target):
    a, g = _with_tap(model, x, target, model.backbone.prenorm)
    return minmax(_up(F.relu((a * g.mean((2, 3), keepdim=True)).sum(1)), x.shape[-2:]))


def gradcampp(model, x, target):
    a, g = _with_tap(model, x, target, model.backbone.final_norm)
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + a.sum((2, 3), keepdim=True) * g3
    alpha = g2 / torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
    w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    return minmax(_up(F.relu((w * a).sum(1)), x.shape[-2:]))


def hirescam(model, x, target):
    a, g = _with_tap(model, x, target, model.backbone.final_norm)
    return minmax(_up(F.relu((a * g).sum(1)), x.shape[-2:]))


def layercam_stage3(model, x, target):
    a, g = _with_tap(model, x, target, model.backbone.stage3)
    return minmax(_up(F.relu((F.relu(g) * a).sum(1)), x.shape[-2:]))


def swin_tcam(model, x, target):
    """Swin-TCAM generalised to any backbone: mean of post-norm Grad-CAM and stage-3 LayerCAM."""
    return minmax(0.5 * gradcam_post(model, x, target) + 0.5 * layercam_stage3(model, x, target))


def _input_grad(model, x, target):
    with torch.enable_grad():
        xi = x.detach().requires_grad_(True)
        _, s = _score(model, xi, target)
        (g,) = torch.autograd.grad(s.sum(), xi)
    return g


def _input_grads(model, points: list[torch.Tensor], target, per_call: int = 32) -> list[torch.Tensor]:
    """Input gradients at several points of the same batch, stacked into calls of ~``per_call`` images
    (one path step per image is GPU-inefficient). Gradients are identical to one call per point."""
    b = points[0].shape[0]
    k = max(1, per_call // b)
    out: list[torch.Tensor] = []
    for i in range(0, len(points), k):
        group = points[i:i + k]
        g = _input_grad(model, torch.cat(group), target.repeat(len(group)))
        out.extend(g.split(b))
    return out


def integrated_gradients(model, x, target, steps: int = 32):
    base = torch.zeros_like(x)
    alphas = (torch.arange(steps, device=x.device) + 0.5) / steps  # midpoint Riemann sum
    grads = _input_grads(model, [base + a * (x - base) for a in alphas], target)
    total = torch.stack(grads).sum(0)
    return minmax(((x - base) * total / steps).sum(1).abs())


def smoothgrad(model, x, target, samples: int = 32, sigma: float = 0.15, seed: int = 0):
    gen = torch.Generator(x.device).manual_seed(seed)
    span = (x.amax((1, 2, 3), keepdim=True) - x.amin((1, 2, 3), keepdim=True))
    noisy = [x + torch.randn(x.shape, generator=gen, device=x.device) * sigma * span for _ in range(samples)]
    total = sum(g.abs() for g in _input_grads(model, noisy, target))
    return minmax((total / samples).sum(1))


def gradient_shap(model, x, target, samples: int = 32, seed: int = 0):
    gen = torch.Generator(x.device).manual_seed(seed)
    bases, points = [], []
    for _ in range(samples):  # same draw order as before: base, then alpha
        base = torch.randn(x.shape, generator=gen, device=x.device) * 0.5
        alpha = torch.rand(x.shape[0], 1, 1, 1, generator=gen, device=x.device)
        bases.append(base)
        points.append(base + alpha * (x - base))
    grads = _input_grads(model, points, target)
    total = sum((x - base) * g for base, g in zip(bases, grads))
    return minmax((total / samples).sum(1).abs())


# Methods that need only logits / input gradients (no module hooks): safe on the compiled FastModel.
INPUT_GRADIENT = {"integrated_gradients", "smoothgrad", "gradient_shap"}


@torch.no_grad()
def _probs(model, x, target, chunk=128):
    out = []
    for part in x.split(chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = model.forward_all(part).logits.float()
        out.append(logits.softmax(1))
    return torch.cat(out)[torch.arange(len(target), device=x.device), target]


@torch.no_grad()
def rise(model, x, target, n: int = 2000, cells: int = 7, p: float = 0.5, seed: int = 0):
    h, w = x.shape[-2:]
    gen = torch.Generator(x.device).manual_seed(seed)
    cell = math.ceil(h / cells)
    out = []
    for i in range(x.shape[0]):
        grid = (torch.rand(n, 1, cells, cells, generator=gen, device=x.device) < p).float()
        up = F.interpolate(grid, size=((cells + 1) * cell, (cells + 1) * cell), mode="bilinear", align_corners=False)
        dx, dy = torch.randint(0, cell, (2,), generator=gen, device=x.device).tolist()
        masks = up[:, :, dy:dy + h, dx:dx + w]
        scores = _probs(model, x[i:i + 1] * masks, target[i].expand(n))
        out.append((scores[:, None, None] * masks[:, 0]).sum(0) / (n * p))
    return minmax(torch.stack(out))


@torch.no_grad()
def lime_grid(model, x, target, samples: int = 1000, patch: int = 16, seed: int = 0, kernel_width: float = 0.25):
    """LIME with a fixed square-patch segmentation (documented deviation from SLIC superpixels)."""
    from src.evaluation.rigor import _baseline

    h, w = x.shape[-2:]
    gh, gw = h // patch, w // patch
    gen = torch.Generator(x.device).manual_seed(seed)
    out = []
    for i in range(x.shape[0]):
        z = (torch.rand(samples, gh * gw, generator=gen, device=x.device) < 0.5).float()
        z[0] = 1
        m = F.interpolate(z.view(samples, 1, gh, gw), size=(h, w), mode="nearest")
        base = _baseline(x[i:i + 1], "blur")
        y = _probs(model, torch.where(m.bool(), x[i:i + 1], base), target[i].expand(samples))
        dist = 1 - z.sum(1) / z.shape[1]  # cosine distance to the all-on sample for binary vectors
        wts = torch.exp(-(dist ** 2) / kernel_width ** 2)
        design = torch.cat([z, torch.ones(samples, 1, device=x.device)], 1)
        wd = design * wts[:, None]
        coef = torch.linalg.solve(design.T @ wd + 1e-3 * torch.eye(design.shape[1], device=x.device), wd.T @ y)
        out.append(F.interpolate(coef[:-1].view(1, 1, gh, gw), size=(h, w), mode="nearest")[0, 0])
    return minmax(F.relu(torch.stack(out)))


@torch.no_grad()
def scorecam(model, x, target, channels: int = 256):
    """Score-CAM on the post-norm grid, restricted to the ``channels`` most active channels (cost control)."""
    feats = _to_bchw(model.forward_all(x).grid.float())
    h, w = x.shape[-2:]
    out = []
    for i in range(x.shape[0]):
        a = feats[i]
        top = a.mean((1, 2)).topk(min(channels, a.shape[0])).indices
        m = minmax(_up(a[top], (h, w)))
        scores = _probs(model, x[i:i + 1] * m[:, None], target[i].expand(len(top)))
        weights = torch.softmax(scores, 0)
        out.append(F.relu((weights[:, None, None] * m).sum(0)))
    return minmax(torch.stack(out))


@torch.no_grad()
def scope_intrinsic(model, x, target):
    if getattr(model, "kind", "") != "scope":
        raise ValueError("scope_intrinsic needs a SCOPE model")
    out = model.forward_all(x)
    return minmax(_up(F.relu(model.explanation(out, target)), x.shape[-2:]))


def bcos_intrinsic(model, x, target):
    if getattr(model, "kind", "") != "bcos":
        raise ValueError("bcos_intrinsic needs a B-cos model")
    return minmax(F.relu(model.contributions(x, target)))


@torch.no_grad()
def pipnet_intrinsic(model, x, target):
    if getattr(model, "kind", "") != "pipnet":
        raise ValueError("pipnet_intrinsic needs a PIP-Net model")
    return minmax(_up(model.explain(x, target), x.shape[-2:]))


@torch.no_grad()
def attnlrp(model, x, target):
    """AttnLRP (Swin V2 backbone only): positive input relevance of the target logit, summed over channels."""
    from src.xai.attnlrp import attnlrp_relevance
    return minmax(attnlrp_relevance(model, x, target).sum(1).clamp_min(0))


def center_gaussian(model, x, target, sigma: float = 0.25):
    h, w = x.shape[-2:]
    yy, xx = torch.meshgrid(torch.linspace(-0.5, 0.5, h, device=x.device), torch.linspace(-0.5, 0.5, w, device=x.device),
                            indexing="ij")
    g = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return g.expand(x.shape[0], h, w).clone()


METHODS: dict[str, Callable] = {
    "gradcam_post": gradcam_post,
    "gradcam_pre": gradcam_pre,
    "gradcampp": gradcampp,
    "hirescam": hirescam,
    "layercam_stage3": layercam_stage3,
    "swin_tcam": swin_tcam,
    "integrated_gradients": integrated_gradients,
    "smoothgrad": smoothgrad,
    "gradient_shap": gradient_shap,
    "rise": rise,
    "lime_grid": lime_grid,
    "scorecam": scorecam,
    "scope": scope_intrinsic,
    "bcos": bcos_intrinsic,
    "pipnet": pipnet_intrinsic,
    "center_gaussian": center_gaussian,
    "attnlrp": attnlrp,
}
EXPENSIVE = {"rise", "lime_grid", "scorecam"}
NEEDS_BACKBONE_TAPS = {"gradcam_post", "gradcam_pre", "gradcampp", "hirescam", "layercam_stage3", "swin_tcam",
                       "scorecam"}  # need ``model.backbone`` feature taps (torchvision Swin / ConvNeXt)
SWIN_ONLY = {"attnlrp"}  # LRP rules written for the torchvision Swin V2 attention
INTRINSIC = {"scope": "scope", "bcos": "bcos", "pipnet": "pipnet"}  # model kind -> its own explanation method


def methods_for(model, requested) -> list[str]:
    """Requested methods applicable to ``model`` plus the model's intrinsic explanation, if it has one."""
    from src.xai.attnlrp import is_swin
    kind = getattr(model, "kind", "")
    methods = [m for m in requested if not (kind in ("bcos", "pipnet") and m in NEEDS_BACKBONE_TAPS)
               and not (m in SWIN_ONLY and not is_swin(model))]
    if kind in INTRINSIC and INTRINSIC[kind] not in methods:
        methods.append(INTRINSIC[kind])
    return methods
MULTIPASS = {"integrated_gradients", "smoothgrad", "gradient_shap"}


def as_numpy(maps: torch.Tensor) -> np.ndarray:
    return maps.detach().float().cpu().numpy()
