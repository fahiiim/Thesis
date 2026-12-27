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


def test_bcn20000_isic_archive_taxonomy(tmp_path):
    """diagnosis_1 is only Benign/Malignant; classes come from diagnosis_3 (diagnosis_2 for vascular lesions).
    Metastasis, scar and unlabelled images stay unlabelled."""
    rows = [("ISIC_1", "Benign", "Benign melanocytic proliferations", "Nevus", "nv"),
            ("ISIC_2", "Malignant", "Malignant melanocytic proliferations (Melanoma)", "Melanoma, NOS", "mel"),
            ("ISIC_3", "Malignant", "Malignant adnexal epithelial proliferations - Follicular", "Basal cell carcinoma", "bcc"),
            ("ISIC_4", "Benign", "Benign epidermal proliferations", "Solar lentigo", "bkl"),
            ("ISIC_5", "Indeterminate", "Indeterminate epidermal proliferations", "Solar or actinic keratosis", "akiec"),
            ("ISIC_6", "Benign", "Benign soft tissue proliferations - Vascular", None, "vasc"),
            ("ISIC_7", "Malignant", "Malignant melanocytic proliferations (Melanoma)", "Melanoma metastasis", None),
            ("ISIC_8", "Benign", None, "Scar", None),
            ("ISIC_9", None, None, None, None)]
    meta = pd.DataFrame(rows, columns=["isic_id", "diagnosis_1", "diagnosis_2", "diagnosis_3", "expected"])
    meta["lesion_id"] = [f"IL_{i}" for i in range(len(meta))]
    meta.drop(columns="expected").to_csv(tmp_path / "metadata.csv", index=False)
    for i in meta.isic_id:
        (tmp_path / f"{i}.jpg").touch()
    f = load_bcn20000(tmp_path).set_index("image_id")
    for image_id, expected in zip(meta.isic_id, meta.expected):
        got = f.loc[image_id, "dx"]
        assert (pd.isna(got) and pd.isna(expected)) or got == expected, (image_id, got, expected)
