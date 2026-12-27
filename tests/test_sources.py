"""External-dataset loaders on the file layouts of the official downloads (checked 2026-12-27)."""

import numpy as np
import pandas as pd

from src.data.sources import load_bcn20000, load_ph2


def test_ph2_official_layout(tmp_path):
    """Criteria share one '||' cell, separated by single '|'; colours follow in their own cell."""
    root = tmp_path / "PH2Dataset"
    lines = ["||   Name || Histological Diagnosis || Clinical Diagnosis || Asymmetry | Pigment Network | Dots/Globules | "
             "Streaks | Regression Areas | Blue-Whitish Veil ||           Colors ||"]
    rng = np.random.default_rng(0)
    for i in range(200):
        name = f"IMD{i:03d}"
        clinical = "2" if i < 40 else str(i % 2)
        network = "AT" if i % 3 == 0 else "T"
        lines.append(f"|| {name} ||                        ||                  {clinical} ||         0 |               "
                     f"{network} |             A |       {'P' if i < 10 else 'A'} |                A |                 "
                     f"{'P' if i == 0 else 'A'} ||             3  4 ||")
        d = root / "PH2 Dataset images" / name
        (d / f"{name}_Dermoscopic_Image").mkdir(parents=True)
        (d / f"{name}_Dermoscopic_Image" / f"{name}.bmp").touch()
        (d / f"{name}_lesion").mkdir()
        (d / f"{name}_lesion" / f"{name}_lesion.bmp").touch()
    root.mkdir(exist_ok=True)
    (root / "PH2_dataset.txt").write_text("\r\n".join(lines) + "\r\n")
    f = load_ph2(tmp_path).set_index("image_id")
    assert len(f) == 200 and (f.dx == "mel").sum() == 40 and (f.dx == "nv").sum() == 160
    assert f.loc["IMD000", "c_atypical_pigment_network"] == 1 and f.loc["IMD001", "c_atypical_pigment_network"] == 0
    assert f.c_streaks.sum() == 10 and f.loc["IMD000", "c_blue_whitish_veil"] == 1
    assert (f.c_color_light_brown == 1).all() and (f.c_color_dark_brown == 1).all() and (f.c_color_black == 0).all()
