"""Batched GPU preprocessing: geometry, colour, colour constancy and synthetic acquisition artifacts.

Images and their mask bit fields share one sampling grid, so lesion and attribute masks stay
aligned through every random transform. Artifacts return a pixel mask of where they were drawn,
which SCOPE uses to penalise explanation mass on them and the Phase 4 audit uses as ground truth.
"""

from __future__ import annotations

import dataclasses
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


def _segment_distance(xx, yy, p0, p1, chunk: int = 4):
    """Distance from each pixel to segments p0->p1. p0, p1: (B, M, 2); xx, yy: (B, H, W).

    The minimum is taken over ``chunk`` segments at a time: identical values, but the (B, M, H, W)
    temporaries (~184 MiB each at B=48, M=20, 224 px) no longer sit next to the CUDA-graph pool."""
    px, py = xx[:, None], yy[:, None]
    out = None
    for s in range(0, p0.shape[1], chunk):
        a, b = p0[:, s:s + chunk], p1[:, s:s + chunk]
        ax, ay = a[..., 0, None, None], a[..., 1, None, None]
        dx, dy = (b - a)[..., 0, None, None], (b - a)[..., 1, None, None]
        t = (((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9)).clamp(0, 1)
        d = torch.sqrt((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2).amin(dim=1)
        out = d if out is None else torch.minimum(out, d)
    return out


_CONST: dict = {}


def _const(values, device) -> torch.Tensor:
    """Cached device constant: creating a CUDA tensor from a host list each step forces a stream sync."""
    key = (repr(values), str(device))
    if key not in _CONST:
        _CONST[key] = torch.tensor(values, dtype=torch.float32, device=device)
    return _CONST[key]


def kind_codes(kinds, device) -> torch.Tensor:
    """List of artifact names / None -> LongTensor codes (index into ARTIFACTS, -1 = untouched)."""
    if isinstance(kinds, torch.Tensor):
        return kinds.to(device=device, dtype=torch.long)
    return torch.tensor([-1 if k is None else ARTIFACTS.index(k) for k in kinds], dtype=torch.long, device=device)


def draw_artifacts(x: torch.Tensor, kinds, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one artifact per image. x in [0, 1], (B, 3, H, W). ``kinds``: list of names/None or a code tensor.

    Fully vectorised (no per-image Python loop, no host round trip): every artifact geometry is drawn for
    the whole batch and selected per image by its code.
    """
    b, _, h, w = x.shape
    dev = x.device
    codes = kind_codes(kinds, dev)
    is_k = lambda name: (codes == ARTIFACTS.index(name))[:, None, None]  # noqa: E731
    xx, yy = _grid(b, h, dev)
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
    patch_colour = torch.rand(b, 3, generator=gen, device=dev) * 0.6 + 0.2
    # compose
    out = torch.where((is_k("ruler") & strip)[:, None], torch.full_like(x, 0.85), x)
    out = torch.where(is_k("vignette")[:, None], out * (1 - 0.92 * vig[:, None]), out)
    region = (is_k("ink") & ink) | (is_k("ruler") & ticks) | (is_k("hair") & hair) | (is_k("patch") & patch)
    palette = _const([[0.42, 0.22, 0.62], [0.1, 0.1, 0.1], [0.0, 0.0, 0.0], [0.18, 0.12, 0.08], [0.0, 0.0, 0.0]], dev)
    colour = torch.where(is_k("patch")[:, :, 0], patch_colour, palette[codes.clamp_min(0)])
    out = torch.where(region[:, None], colour[:, :, None, None], out)
    art = region | (is_k("ruler") & strip) | (is_k("vignette") & (vig > 0.5))
    return out, art


def photometric(x: torch.Tensor, cfg: AugConfig, gen: torch.Generator) -> torch.Tensor:
    """Per-image contrast, saturation, brightness and channel-gain jitter on [0, 1] images."""
    b, dev = x.shape[0], x.device
    bri = 1 + cfg.brightness * (2 * _rand(b, gen, dev) - 1)
    con = 1 + cfg.contrast * (2 * _rand(b, gen, dev) - 1)
    sat = 1 + cfg.saturation * (2 * _rand(b, gen, dev) - 1)
    gain = 1 + cfg.channel_gain * (2 * torch.rand(b, 3, generator=gen, device=dev) - 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * con[:, None, None, None] + mean
    grey = x.mean(1, keepdim=True)
    x = (grey + (x - grey) * sat[:, None, None, None]) * bri[:, None, None, None] * gain[:, :, None, None]
    return x.clamp(0, 1)


def normalise(x: torch.Tensor) -> torch.Tensor:
    dev = x.device
    x = (x - _const(MEAN, dev)[None, :, None, None]) / _const(STD, dev)[None, :, None, None]
    return x.contiguous(memory_format=torch.channels_last)


def prepare_pair(images_u8: torch.Tensor, masks_u8: torch.Tensor, cfg: AugConfig, gen: torch.Generator,
                 shift_px: int = 4, out_size: int = INPUT_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Two views for PIP-Net's patch-alignment loss: one shared geometric warp (crop, rotation, flip), then per
    view an independent photometric jitter and a translation of up to ``shift_px`` pixels (the official code
    uses a shared crop / shape augmentation and per-view colour augmentation plus an 8-pixel random crop)."""
    x, _, _ = prepare(images_u8, masks_u8, True, dataclasses.replace(cfg, brightness=0.0, contrast=0.0,
                      saturation=0.0, channel_gain=0.0, artifact_prob=0.0), gen, out_size=out_size)
    x01 = x.float() * _const(STD, x.device)[None, :, None, None] + _const(MEAN, x.device)[None, :, None, None]
    views = []
    for _ in range(2):
        b, dev = x01.shape[0], x01.device
        shift = (2 * torch.rand(b, 2, generator=gen, device=dev) - 1) * (2 * shift_px / out_size)
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = 1.0, 1.0, shift
        grid = F.affine_grid(theta, (b, 3, out_size, out_size), align_corners=False)
        v = F.grid_sample(x01, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        views.append(normalise(photometric(v, cfg, gen)))
    return views[0], views[1]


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
        x = photometric(x, cfg, gen)
    else:
        x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", antialias=True, align_corners=False)
        masks = F.interpolate(masks_u8[:, None].float(), size=(out_size, out_size), mode="nearest")[:, 0].to(torch.uint8)
    if artifact_kinds is None and train and cfg.artifact_prob > 0:
        allowed = _const([float(ARTIFACTS.index(k)) for k in cfg.artifact_kinds], dev)
        which = allowed[(_rand(b, gen, dev) * len(cfg.artifact_kinds)).long().clamp_max(len(cfg.artifact_kinds) - 1)]
        artifact_kinds = torch.where(_rand(b, gen, dev) < cfg.artifact_prob, which.long(), -1)
    if artifact_kinds is not None:
        x, art = draw_artifacts(x, artifact_kinds, gen)
    else:
        art = torch.zeros(b, out_size, out_size, dtype=torch.bool, device=dev)
    return normalise(x), masks, art
