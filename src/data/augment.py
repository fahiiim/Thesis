"""Batched GPU preprocessing: geometry, colour, colour constancy and synthetic acquisition artifacts.

Images and their mask bit fields share one sampling grid, so lesion and attribute masks stay
aligned through every random transform. Artifacts return a pixel mask of where they were drawn,
which SCOPE uses to penalise explanation mass on them and the Phase 4 audit uses as ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.data.schema import INPUT_SIZE, MEAN, STD

ARTIFACTS = ("ink", "ruler", "vignette", "hair", "patch")


@dataclass
class AugConfig:
    scale_min: float = 0.65          # min crop area fraction
    ratio: float = 0.2               # log aspect-ratio jitter
    rotate: bool = True              # full rotation (dermoscopy is orientation-free)
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.15
    channel_gain: float = 0.05
    color_constancy: bool = True     # Shades-of-Gray, p = 6, train and eval
    artifact_prob: float = 0.0       # SCOPE default 0.3 (configs), black-box 0.0
    artifact_kinds: tuple = ARTIFACTS


def _rand(n: int, gen: torch.Generator, device) -> torch.Tensor:
    return torch.rand(n, generator=gen, device=device)


def shades_of_gray(x: torch.Tensor, p: float = 6.0) -> torch.Tensor:
    illum = x.clamp_min(1e-6).pow(p).mean(dim=(2, 3), keepdim=True).pow(1.0 / p)
    gain = illum.mean(dim=1, keepdim=True) / illum.clamp_min(1e-6)
    return (x * gain).clamp(0, 1)


def _grid(n: int, size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    lin = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return xx.expand(n, size, size), yy.expand(n, size, size)


def _segment_distance(xx, yy, p0, p1):
    """Distance from each pixel to segments p0->p1. p0, p1: (B, M, 2); xx, yy: (B, H, W)."""
    px, py = xx[:, None], yy[:, None]
    ax, ay = p0[..., 0, None, None], p0[..., 1, None, None]
    dx, dy = (p1 - p0)[..., 0, None, None], (p1 - p0)[..., 1, None, None]
    t = (((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9)).clamp(0, 1)
    return torch.sqrt((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2).amin(dim=1)


def draw_artifacts(x: torch.Tensor, kinds: list[str | None], gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one artifact per image (kind None = untouched). x in [0, 1], (B, 3, H, W)."""
    b, _, h, w = x.shape
    dev = x.device
    xx, yy = _grid(b, h, dev)
    art = torch.zeros(b, h, w, device=dev)
    colour = torch.zeros(b, 3, device=dev)
    r = lambda: _rand(b, gen, dev)  # noqa: E731
    px = 1.0 / h
    # ink: partial ellipse ring around the centre, purple-blue marker
    cx, cy = 0.5 + 0.08 * (r() - 0.5), 0.5 + 0.08 * (r() - 0.5)
    ax_, ay_ = 0.33 + 0.14 * r(), 0.33 + 0.14 * r()
    rad = torch.sqrt(((xx - cx[:, None, None]) / ax_[:, None, None]) ** 2 + ((yy - cy[:, None, None]) / ay_[:, None, None]) ** 2)
    ang = torch.atan2(yy - cy[:, None, None], xx - cx[:, None, None])
    start, span = (r() * 2 - 1) * math.pi, (0.4 + 1.2 * r()) * math.pi
    in_arc = torch.remainder(ang - start[:, None, None], 2 * math.pi) < span[:, None, None]
    thick = (2 + 4 * r())[:, None, None] * px
    ink = ((rad - 1).abs() * torch.minimum(ax_, ay_)[:, None, None] < thick) & in_arc
    # ruler: light strip along one border with dark ticks
    side = (r() * 4).long()
    pos = torch.stack([xx, yy, 1 - xx, 1 - yy], 1).gather(1, side[:, None, None, None].expand(b, 1, h, w))[:, 0]
    along = torch.stack([yy, xx, yy, xx], 1).gather(1, side[:, None, None, None].expand(b, 1, h, w))[:, 0]
    width = (10 + 8 * r())[:, None, None] * px
    strip = pos < width
    period = (6 + 4 * r())[:, None, None] * px
    ticks = strip & (torch.remainder(along, period) < 1.5 * px) & (pos < width * 0.7)
    # vignette: dark circular field-of-view border
    rr = torch.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / math.sqrt(0.5)
    r0 = (0.72 + 0.2 * r())[:, None, None]
    vig = ((rr - r0) / 0.08).clamp(0, 1)
    # hair: five dark polylines of four segments each
    m = 20
    starts = torch.rand(b, 5, 1, 2, generator=gen, device=dev)
    steps = (torch.rand(b, 5, 4, 2, generator=gen, device=dev) - 0.5) * 0.35
    pts = torch.cat([starts, starts + steps.cumsum(2)], 2)
    hair = _segment_distance(xx, yy, pts[:, :, :-1].reshape(b, m, 2), pts[:, :, 1:].reshape(b, m, 2)) < (0.6 + 0.8 * r())[:, None, None] * px
    # patch: round coloured sticker near the border
    theta = r() * 2 * math.pi
    pcx, pcy = 0.5 + 0.42 * torch.cos(theta), 0.5 + 0.42 * torch.sin(theta)
    patch = torch.sqrt((xx - pcx[:, None, None]) ** 2 + (yy - pcy[:, None, None]) ** 2) < (6 + 8 * r())[:, None, None] * px
    out = x.clone()
    for i, kind in enumerate(kinds):
        if kind is None:
            continue
        if kind == "ink":
            region, col = ink[i], torch.tensor([0.42, 0.22, 0.62], device=dev)
        elif kind == "ruler":
            out[i] = torch.where(strip[i], 0.85 * torch.ones_like(out[i]), out[i])
            region, col = ticks[i], torch.tensor([0.1, 0.1, 0.1], device=dev)
            art[i] = strip[i].float()
        elif kind == "vignette":
            out[i] = out[i] * (1 - 0.92 * vig[i])
            art[i] = (vig[i] > 0.5).float()
            continue
        elif kind == "hair":
            region, col = hair[i], torch.tensor([0.18, 0.12, 0.08], device=dev)
        elif kind == "patch":
            region, col = patch[i], torch.rand(3, generator=gen, device=dev) * 0.6 + 0.2
        else:
            raise ValueError(kind)
        colour[i] = col
        out[i] = torch.where(region, col[:, None, None].expand(3, h, w), out[i])
        art[i] = torch.maximum(art[i], region.float())
    return out, art > 0.5


def prepare(images_u8: torch.Tensor, masks_u8: torch.Tensor, train: bool, cfg: AugConfig, gen: torch.Generator,
            out_size: int = INPUT_SIZE, artifact_kinds: list[str | None] | None = None):
    """Return normalised input (B,3,S,S), mask bits (B,S,S) uint8 and artifact mask (B,S,S) bool."""
    x = images_u8.float().div_(255)
    b, dev = x.shape[0], x.device
    if cfg.color_constancy:
        x = shades_of_gray(x)
    if train:
        area = cfg.scale_min + (1 - cfg.scale_min) * _rand(b, gen, dev)
        logr = (2 * _rand(b, gen, dev) - 1) * cfg.ratio
        sx, sy = torch.sqrt(area * torch.exp(logr)).clamp(max=1), torch.sqrt(area / torch.exp(logr)).clamp(max=1)
        angle = (2 * math.pi * _rand(b, gen, dev)) if cfg.rotate else torch.zeros(b, device=dev)
        flip = torch.where(_rand(b, gen, dev) < 0.5, -1.0, 1.0)
        tx, ty = (2 * _rand(b, gen, dev) - 1) * (1 - sx), (2 * _rand(b, gen, dev) - 1) * (1 - sy)
        cos, sin = torch.cos(angle), torch.sin(angle)
        theta = torch.stack([torch.stack([sx * cos * flip, -sy * sin, tx], 1),
                             torch.stack([sx * sin * flip, sy * cos, ty], 1)], 1)
        grid = F.affine_grid(theta, (b, 3, out_size, out_size), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        masks = F.grid_sample(masks_u8[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                              align_corners=False)[:, 0].to(torch.uint8)
        bri = 1 + cfg.brightness * (2 * _rand(b, gen, dev) - 1)
        con = 1 + cfg.contrast * (2 * _rand(b, gen, dev) - 1)
        sat = 1 + cfg.saturation * (2 * _rand(b, gen, dev) - 1)
        gain = 1 + cfg.channel_gain * (2 * torch.rand(b, 3, generator=gen, device=dev) - 1)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * con[:, None, None, None] + mean
        grey = x.mean(1, keepdim=True)
        x = (grey + (x - grey) * sat[:, None, None, None]) * bri[:, None, None, None] * gain[:, :, None, None]
        x = x.clamp(0, 1)
    else:
        x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", antialias=True, align_corners=False)
        masks = F.interpolate(masks_u8[:, None].float(), size=(out_size, out_size), mode="nearest")[:, 0].to(torch.uint8)
    if artifact_kinds is None and train and cfg.artifact_prob > 0:
        pick = _rand(b, gen, dev)
        which = (_rand(b, gen, dev) * len(cfg.artifact_kinds)).long().tolist()
        artifact_kinds = [cfg.artifact_kinds[k] if p < cfg.artifact_prob else None for k, p in zip(which, pick.tolist())]
    if artifact_kinds is not None and any(k is not None for k in artifact_kinds):
        x, art = draw_artifacts(x, artifact_kinds, gen)
    else:
        art = torch.zeros(b, out_size, out_size, dtype=torch.bool, device=dev)
    mean_t = torch.tensor(MEAN, device=dev)[None, :, None, None]
    std_t = torch.tensor(STD, device=dev)[None, :, None, None]
    x = ((x - mean_t) / std_t).contiguous(memory_format=torch.channels_last)
    return x, masks, art
