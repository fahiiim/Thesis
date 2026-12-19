"""Image and mask bits stay aligned through the random geometry; artifacts report their pixels."""

import pytest

torch = pytest.importorskip("torch")
from src.data.augment import AugConfig, prepare  # noqa: E402


def test_mask_alignment_under_random_geometry():
    gen = torch.Generator().manual_seed(0)
    img = torch.zeros(4, 3, 256, 256, dtype=torch.uint8)
    img[:, :, 96:160, 64:192] = 255
    masks = torch.zeros(4, 256, 256, dtype=torch.uint8)
    masks[:, 96:160, 64:192] = 1
    x, m, _ = prepare(img, masks, True, AugConfig(color_constancy=False, brightness=0, contrast=0, saturation=0,
                                                  channel_gain=0), gen)
    bright = x.mean(1) > 1.0
    agree = (bright == (m > 0)).float().mean()
    assert agree > 0.97


def test_artifacts_mark_pixels():
    gen = torch.Generator().manual_seed(1)
    img = torch.full((5, 3, 256, 256), 128, dtype=torch.uint8)
    masks = torch.zeros(5, 256, 256, dtype=torch.uint8)
    _, _, art = prepare(img, masks, False, AugConfig(), gen,
                        artifact_kinds=["ink", "ruler", "vignette", "hair", "patch"])
    assert (art.flatten(1).sum(1) > 0).all()
