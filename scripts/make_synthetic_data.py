"""Write a small synthetic dataset in the official raw layouts, for smoke-testing every phase.

    python -m scripts.make_synthetic_data --out data/synthetic/raw
    python -m scripts.prepare_data --raw data/synthetic/raw --registry data/synthetic/registry \
        --cache data/synthetic/cache --allow-missing-required

Images are skin-coloured backgrounds with one class-coloured lesion, so a model can learn them.
Never mix these files with real data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HAM = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
COLOUR = {"akiec": (170, 90, 80), "bcc": (200, 150, 160), "bkl": (120, 90, 60), "df": (150, 110, 90),
          "mel": (40, 25, 30), "nv": (110, 70, 50), "vasc": (180, 40, 60), "scc": (190, 120, 110)}
PROBS = [0.04, 0.05, 0.11, 0.02, 0.11, 0.64, 0.03]


def draw(rng, dx, size=(300, 225)):
    w, h = size
    bg = np.clip(np.array([220, 175, 150]) + rng.normal(0, 8, 3), 0, 255)
    img = np.ones((h, w, 3)) * bg + rng.normal(0, 6, (h, w, 3))
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    mask = Image.new("L", size, 0)
    cx, cy = w / 2 + rng.normal(0, 15), h / 2 + rng.normal(0, 12)
    rx, ry = rng.uniform(30, 70), rng.uniform(25, 60)
    box = [cx - rx, cy - ry, cx + rx, cy + ry]
    col = tuple(int(np.clip(c + rng.normal(0, 10), 0, 255)) for c in COLOUR[dx])
    ImageDraw.Draw(pil).ellipse(box, fill=col)
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    attr = Image.new("L", size, 0)
    if dx in ("mel", "nv"):  # a 'pigment network' attribute patch inside the lesion
        ImageDraw.Draw(attr).ellipse([cx - rx / 3, cy - ry / 3, cx + rx / 3, cy + ry / 3], fill=255)
    return pil, mask, attr


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/synthetic/raw"))
    p.add_argument("--n-ham", type=int, default=700)
    p.add_argument("--n-other", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    ham_dir, i18, i19 = a.out / "ham10000", a.out / "isic2018", a.out / "isic2019"
    for d in (ham_dir / "images", ham_dir / "masks", i18 / "attr", i19 / "ISIC_2019_Training_Input"):
        d.mkdir(parents=True, exist_ok=True)
    meta, gt, md = [], [], []
    lesion = 0
    for i in range(a.n_ham):
        dx = rng.choice(HAM, p=PROBS)
        if i == 0 or rng.random() > 0.2:  # ~20% are second views of the previous lesion
            lesion += 1
        else:
            dx = meta[-1]["dx"]
        iid = f"ISIC_{i:07d}"
        img, mask, attr = draw(rng, dx)
        img.save(ham_dir / "images" / f"{iid}.jpg", quality=92)
        img.save(i19 / "ISIC_2019_Training_Input" / f"{iid}.jpg", quality=92)
        mask.save(ham_dir / "masks" / f"{iid}_segmentation.png")
        if i % 3 == 0:
            for name in ("pigment_network", "negative_network", "streaks", "milia_like_cyst", "globules"):
                (attr if name == "pigment_network" else Image.new("L", attr.size, 0)).save(
                    i18 / "attr" / f"{iid}_attribute_{name}.png")
        meta.append({"lesion_id": f"HAM_{lesion:07d}", "image_id": iid, "dx": dx, "dx_type": "histo",
                     "age": 50, "sex": "male", "localization": "back", "dataset": "vidir_modern"})
        md.append({"image": iid, "age_approx": 50, "anatom_site_general": "back", "lesion_id": f"HAM_{lesion:07d}", "sex": "male"})
        gt.append({"image": iid, "dx": dx})
    for j in range(a.n_other):
        src = "BCN" if j % 2 == 0 else "MSK4"
        dx = rng.choice(HAM + ["scc"], p=[0.08, 0.12, 0.12, 0.02, 0.2, 0.4, 0.02, 0.04])
        iid = f"ISIC_{a.n_ham + j + 50000:07d}"
        img, _, _ = draw(rng, dx)
        img.save(i19 / "ISIC_2019_Training_Input" / f"{iid}.jpg", quality=92)
        md.append({"image": iid, "age_approx": 60, "anatom_site_general": "back", "lesion_id": f"{src}_{j:07d}", "sex": "female"})
        gt.append({"image": iid, "dx": dx})
    pd.DataFrame(meta).to_csv(ham_dir / "HAM10000_metadata.csv", index=False)
    cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    back = {"mel": "MEL", "nv": "NV", "bcc": "BCC", "akiec": "AK", "bkl": "BKL", "df": "DF", "vasc": "VASC", "scc": "SCC"}
    gtf = pd.DataFrame([{"image": r["image"], **{c: float(back[r["dx"]] == c) for c in cols}} for r in gt])
    gtf.to_csv(i19 / "ISIC_2019_Training_GroundTruth.csv", index=False)
    pd.DataFrame(md).to_csv(i19 / "ISIC_2019_Training_Metadata.csv", index=False)
    print(f"Synthetic raw data written to {a.out}")


if __name__ == "__main__":
    main()
