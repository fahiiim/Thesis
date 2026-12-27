"""Parsers that turn each downloaded dataset into rows of one shared schema.

Every parser returns a DataFrame with at least:
    dataset, image_id, canonical_id, path, patient_id, lesion_id, source, dx, dx_raw
and optionally fitzpatrick, official_split, mel_binary and concept columns ``c_<concept>``.

Parsers fail loudly with the expected layout when files are missing. File layouts follow the
official releases; check the Phase 0 audit counts against ``EXPECTED_COUNTS``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import CONCEPTS, ISIC18_ATTRIBUTES

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
ISIC_ID = re.compile(r"(ISIC_\d{7})")


def canonical_isic(name: str) -> str | None:
    match = ISIC_ID.search(str(name))
    return match.group(1) if match else None


def index_images(root: Path) -> dict[str, Path]:
    """Map file stem -> path for every image below ``root`` (first match wins, sorted)."""
    out: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in IMAGE_EXT and path.is_file():
            out.setdefault(path.stem, path)
    return out


def _find(root: Path, patterns: list[str]) -> Path:
    for pattern in patterns:
        hits = sorted(root.rglob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"None of {patterns} found under {root}")


def _empty_concepts(frame: pd.DataFrame) -> pd.DataFrame:
    for name in CONCEPTS:
        if f"c_{name}" not in frame:
            frame[f"c_{name}"] = np.nan
    return frame


def _finish(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    frame["dataset"] = dataset
    for column in ("patient_id", "lesion_id", "source", "fitzpatrick", "official_split", "mel_binary"):
        if column not in frame:
            frame[column] = np.nan
    if "canonical_id" not in frame:
        frame["canonical_id"] = frame.image_id.map(canonical_isic)
    missing = frame.path.isna()
    if missing.any():
        examples = frame.loc[missing, "image_id"].head(5).tolist()
        raise FileNotFoundError(f"{dataset}: {missing.sum()} images listed in metadata are missing, e.g. {examples}")
    frame["path"] = frame.path.astype(str)
    return _empty_concepts(frame)


# --------------------------------------------------------------------------- HAM10000
def load_ham10000(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(_find(root, ["HAM10000_metadata.csv", "HAM10000_metadata*"]))
    images = index_images(root)
    if len(images) < len(meta) and (root.parent / "isic2019").exists():
        # The ISIC 2019 training set contains all 10,015 HAM10000 images under the same ISIC ids, so the
        # separate HAM10000 image archives are optional. Missing images are taken from data/raw/isic2019.
        for stem, path in index_images(root.parent / "isic2019").items():
            images.setdefault(stem, path)
    frame = meta.rename(columns={"dx": "dx_raw"})
    frame["dx"] = frame.dx_raw.str.lower()
    frame["path"] = frame.image_id.map(images)
    # HAM10000 'dataset' column names the acquisition site (vidir_modern, rosendahl, ...).
    frame["source"] = "ham_" + frame.get("dataset", pd.Series("unknown", index=frame.index)).astype(str)
    frame = frame.drop(columns=[c for c in ("dataset",) if c in frame])
    frame["canonical_id"] = frame.image_id
    return _finish(frame[["image_id", "canonical_id", "path", "lesion_id", "source", "dx", "dx_raw"]].copy(), "ham10000")


def load_ham10000_masks(root: Path) -> pd.DataFrame:
    """Tschandl lesion segmentations shipped with HAM10000 (one PNG per image)."""
    hits = [p for p in root.rglob("*_segmentation.png")]
    return pd.DataFrame({"canonical_id": [canonical_isic(p.name) for p in hits],
                         "lesion_mask_path": [str(p) for p in hits]}).dropna()


# --------------------------------------------------------------------------- ISIC 2018 Task 1/2
def load_isic2018_masks(root: Path) -> pd.DataFrame:
    """Lesion masks (Task 1) and attribute masks (Task 2) keyed by ISIC id."""
    rows: dict[str, dict[str, str]] = {}
    for path in root.rglob("*.png"):
        cid = canonical_isic(path.name)
        if cid is None:
            continue
        stem = path.stem
        if stem.endswith("_segmentation"):
            rows.setdefault(cid, {})["lesion_mask_path"] = str(path)
            continue
        for attribute in ISIC18_ATTRIBUTES:
            if stem.endswith(f"_attribute_{attribute}"):
                rows.setdefault(cid, {})[f"attr_{attribute}_path"] = str(path)
    if not rows:
        raise FileNotFoundError(f"No ISIC 2018 masks found under {root}")
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "canonical_id"
    return frame.reset_index()


# --------------------------------------------------------------------------- ISIC 2019
ISIC2019_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl",
                "DF": "df", "VASC": "vasc", "SCC": "scc", "UNK": None}


def load_isic2019(root: Path) -> pd.DataFrame:
    truth = pd.read_csv(_find(root, ["ISIC_2019_Training_GroundTruth.csv"]))
    meta = pd.read_csv(_find(root, ["ISIC_2019_Training_Metadata.csv"]))
    images = index_images(root)
    onehot = truth.drop(columns=["image"])
    truth["dx_raw"] = onehot.idxmax(axis=1)
    truth["dx"] = truth.dx_raw.map(ISIC2019_MAP)
    frame = truth[["image", "dx_raw", "dx"]].merge(meta, on="image", how="left")
    frame = frame.rename(columns={"image": "image_id"})
    frame["path"] = frame.image_id.map(images)
    frame["canonical_id"] = frame.image_id.map(canonical_isic)
    lesion = frame.get("lesion_id", pd.Series(np.nan, index=frame.index)).astype("string")
    prefix = lesion.str.extract(r"^([A-Za-z]+)", expand=False).str.lower()
    source = prefix.map({"ham": "ham", "bcn": "bcn", "msk": "msk"})
    downsampled = frame.image_id.str.contains("_downsampled")
    frame["source"] = source.fillna(pd.Series(np.where(downsampled, "msk", "unknown"), index=frame.index))
    frame["lesion_id"] = lesion
    return _finish(frame[["image_id", "canonical_id", "path", "lesion_id", "source", "dx", "dx_raw"]].copy(), "isic2019")


# --------------------------------------------------------------------------- ISIC 2020
ISIC2020_MAP = {"melanoma": "mel", "nevus": "nv", "seborrheic keratosis": "bkl", "lentigo NOS": "bkl",
                "solar lentigo": "bkl", "lichenoid keratosis": "bkl"}


def load_isic2020(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(_find(root, ["ISIC_2020_Training_GroundTruth_v2.csv", "ISIC_2020_Training_GroundTruth.csv", "train.csv"]))
    images = index_images(root)
    frame = meta.rename(columns={"image_name": "image_id", "diagnosis": "dx_raw", "target": "mel_binary"})
    frame["dx"] = frame.dx_raw.map(ISIC2020_MAP)
    frame["path"] = frame.image_id.map(images)
    frame["source"] = "isic2020"
    return _finish(frame[["image_id", "path", "patient_id", "lesion_id", "source", "dx", "dx_raw", "mel_binary"]].copy(), "isic2020")


def load_isic2020_duplicates(root: Path) -> pd.DataFrame:
    try:
        dup = pd.read_csv(_find(root, ["ISIC_2020_Training_Duplicates.csv"]))
    except FileNotFoundError:
        return pd.DataFrame(columns=["image_id_a", "image_id_b"])
    dup.columns = ["image_id_a", "image_id_b"][: len(dup.columns)]
    return dup


# --------------------------------------------------------------------------- BCN20000 (2024 release)
BCN_MAP = {"NV": "nv", "MEL": "mel", "BCC": "bcc", "BKL": "bkl", "AK": "akiec", "AKIEC": "akiec",
           "SCC": "scc", "DF": "df", "VASC": "vasc"}
# ISIC Archive downloads (since 2024) carry a hierarchical taxonomy: diagnosis_1 is only Benign/Malignant/
# Indeterminate, so the class comes from diagnosis_3 (diagnosis_2 for vascular lesions, whose diagnosis_3 is empty).
# Checked 2026-12-27 against the ISIC 2019 ground truth on the 12,413 BCN images both releases share: zero
# disagreements. Melanoma metastasis, scar and unlabelled images are outside the 8-class label space and appear in
# no ISIC 2019 label; they stay unlabelled (dx NaN) and are excluded from scoring.
BCN_TAXONOMY_3 = {"Nevus": "nv", "Melanoma, NOS": "mel", "Basal cell carcinoma": "bcc", "Seborrheic keratosis": "bkl",
                  "Solar lentigo": "bkl", "Solar or actinic keratosis": "akiec", "Squamous cell carcinoma, NOS": "scc",
                  "Dermatofibroma": "df"}
BCN_TAXONOMY_2 = {"Benign soft tissue proliferations - Vascular": "vasc"}


def load_bcn20000(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(_find(root, ["*bcn*metadata*.csv", "*metadata*.csv"]))
    id_col = next(c for c in ("isic_id", "bcn_filename", "image", "image_id", "filename") if c in meta)
    dx_col = next(c for c in ("diagnosis", "dx", "diagnosis_1", "label") if c in meta)
    images = index_images(root)
    if "diagnosis_3" in meta:  # ISIC Archive hierarchical taxonomy
        meta = meta.assign(dx_raw=meta.diagnosis_3.fillna(meta.get("diagnosis_2")),
                           dx=meta.diagnosis_3.map(BCN_TAXONOMY_3).fillna(meta.get("diagnosis_2").map(BCN_TAXONOMY_2)))
        frame = meta.rename(columns={id_col: "image_id"})
    else:  # original BCN20000 release: one diagnosis code per image
        frame = meta.rename(columns={id_col: "image_id", dx_col: "dx_raw"})
        frame["dx"] = frame.dx_raw.astype(str).str.upper().map(BCN_MAP)
    frame["image_id"] = frame.image_id.astype(str).str.replace(r"\.\w+$", "", regex=True)
    frame["path"] = frame.image_id.map(images)
    frame["source"] = "bcn"
    keep = ["image_id", "path", "lesion_id", "source", "dx", "dx_raw"] + (["patient_id"] if "patient_id" in frame else [])
    return _finish(frame.reindex(columns=keep).copy(), "bcn20000")


# --------------------------------------------------------------------------- PH2
def load_ph2(root: Path) -> pd.DataFrame:
    """PH2_dataset.txt rows: '||' separates name, histology, clinical dx, the dermoscopic criteria and the colours;
    inside the criteria cell a single '|' separates asymmetry, pigment network, dots/globules, streaks, regression
    and blue-whitish veil (official file layout, checked 2026-12-27). Cells are split on both."""
    text = _find(root, ["PH2_dataset.txt"]).read_text(errors="ignore").splitlines()
    rows = []
    for line in text:
        cells = [sub.strip() for c in line.split("||") for sub in c.split("|")]
        if not any(c.startswith("IMD") for c in cells):
            continue
        name_i = next(i for i, c in enumerate(cells) if c.startswith("IMD"))
        fields = cells[name_i:]
        rows.append(fields)
    if len(rows) != 200:
        raise ValueError(f"PH2: parsed {len(rows)} rows, expected 200. Check PH2_dataset.txt format.")
    networks = {r[4] for r in rows if len(r) > 4}
    if not networks <= {"T", "AT"}:
        raise ValueError(f"PH2: unexpected pigment-network codes {sorted(networks)[:5]}; the column layout differs.")
    images = {p.stem: p for p in root.rglob("*.bmp") if p.stem.startswith("IMD") and "_" not in p.stem}
    masks = {p.stem.split("_")[0]: p for p in root.rglob("*_lesion.bmp")}
    records = []
    for f in rows:
        f = f + [""] * (16 - len(f))
        name, clinical = f[0], f[2]
        network, dots, streaks, regression, veil = f[4], f[5], f[6], f[7], f[8]
        colours = " ".join(f[9:]).split()
        rec = {"image_id": name, "path": images.get(name), "lesion_mask_path": str(masks[name]) if name in masks else None,
               "dx_raw": clinical, "dx": {"0": "nv", "1": "nv", "2": "mel"}.get(clinical),
               "c_pigment_network": float(network in ("T", "AT")),
               "c_atypical_pigment_network": float(network == "AT"),
               "c_dots_globules": float(dots in ("T", "AT")),
               "c_irregular_dots_globules": float(dots == "AT"),
               "c_streaks": float(streaks == "P"),
               "c_regression_structures": float(regression == "P"),
               "c_blue_whitish_veil": float(veil == "P")}
        # PH2 colour codes: 1 white, 2 red, 3 light brown, 4 dark brown, 5 blue-gray, 6 black.
        for code, concept in zip("123456", ["white", "red", "light_brown", "dark_brown", "blue_gray", "black"]):
            rec[f"c_color_{concept}"] = float(code in colours)
        records.append(rec)
    frame = pd.DataFrame(records)
    frame["source"] = "ph2"
    frame["canonical_id"] = None
    return _finish(frame, "ph2")


# --------------------------------------------------------------------------- Derm7pt
def _derm7pt_dx(value: str) -> str | None:
    v = str(value).lower()
    if v.startswith("melanoma"):
        return "mel"
    if "nevus" in v:
        return "nv"
    if "basal cell" in v:
        return "bcc"
    if "seborrheic" in v or v == "lentigo":
        return "bkl"
    if "dermatofibroma" in v:
        return "df"
    if "vascular" in v:
        return "vasc"
    return None


def load_derm7pt(root: Path) -> pd.DataFrame:
    meta_path = _find(root, ["meta.csv"])
    meta = pd.read_csv(meta_path)
    image_root = meta_path.parent.parent / "images"
    if not image_root.exists():
        image_root = root
    frame = pd.DataFrame({"image_id": "derm7pt_" + meta.case_num.astype(str),
                          "path": [image_root / p if (image_root / p).exists() else None for p in meta.derm],
                          "dx_raw": meta.diagnosis, "dx": meta.diagnosis.map(_derm7pt_dx)})
    pn, st = meta.pigment_network.str.lower(), meta.streaks.str.lower()
    dg, pig = meta.dots_and_globules.str.lower(), meta.pigmentation.str.lower()
    rs, bv = meta.regression_structures.str.lower(), meta.blue_whitish_veil.str.lower()
    vs = meta.vascular_structures.str.lower()
    frame["c_pigment_network"] = (pn != "absent").astype(float)
    frame["c_atypical_pigment_network"] = (pn == "atypical").astype(float)
    frame["c_streaks"] = (st != "absent").astype(float)
    frame["c_irregular_streaks"] = (st == "irregular").astype(float)
    frame["c_dots_globules"] = (dg != "absent").astype(float)
    frame["c_irregular_dots_globules"] = (dg == "irregular").astype(float)
    frame["c_irregular_pigmentation"] = pig.str.contains("irregular").astype(float)
    frame["c_regression_structures"] = (rs != "absent").astype(float)
    frame["c_blue_whitish_veil"] = (bv == "present").astype(float)
    frame["c_vascular_structures"] = (vs != "absent").astype(float)
    frame["c_atypical_vascular"] = vs.isin(["dotted", "linear irregular"]).astype(float)
    frame["c_arborizing_vessels"] = (vs == "arborizing").astype(float)
    split = pd.Series("unassigned", index=meta.index, dtype=object)
    for name, file in (("train", "train_indexes.csv"), ("valid", "valid_indexes.csv"), ("test", "test_indexes.csv")):
        try:
            idx = pd.read_csv(meta_path.parent / file).iloc[:, -1].astype(int).to_numpy()
            split.iloc[idx] = name
        except FileNotFoundError:
            pass
    frame["official_split"] = split.to_numpy()
    frame["source"] = "derm7pt"
    frame["canonical_id"] = None
    return _finish(frame, "derm7pt")


# --------------------------------------------------------------------------- PAD-UFES-20
PAD_MAP = {"ACK": "akiec", "BCC": "bcc", "MEL": "mel", "NEV": "nv", "SCC": "scc", "SEK": "bkl"}


def load_pad_ufes20(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(_find(root, ["metadata.csv"]))
    images = index_images(root)
    frame = pd.DataFrame({"image_id": meta.img_id.str.replace(r"\.\w+$", "", regex=True),
                          "patient_id": "pad_" + meta.patient_id.astype(str),
                          "lesion_id": "pad_" + meta.lesion_id.astype(str),
                          "dx_raw": meta.diagnostic, "dx": meta.diagnostic.map(PAD_MAP),
                          "fitzpatrick": meta.get("fitspatrick", meta.get("fitzpatrick"))})
    frame["path"] = frame.image_id.map(images)
    frame["source"] = "pad_ufes20"
    frame["canonical_id"] = None
    return _finish(frame, "pad_ufes20")


# --------------------------------------------------------------------------- DDI
def _ddi_dx(value: str) -> str | None:
    v = str(value).lower()
    for key, dx in (("melanoma", "mel"), ("basal-cell", "bcc"), ("squamous-cell", "scc"),
                    ("seborrheic-keratosis", "bkl"), ("dermatofibroma", "df"), ("nevus", "nv"), ("nevi", "nv")):
        if key in v:
            return dx
    return None


# SkinCon concepts with an unambiguous counterpart in our vocabulary (2026-12-27). Brown (hyperpigmentation) is not
# used: it does not separate light from dark brown. Blue and Gray have no positive image in DDI.
SKINCON_TO_OURS = {"color_red": "Erythema", "color_black": "Black", "color_white": "White(Hypopigmentation)"}


def load_ddi(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(_find(root, ["ddi_metadata.csv"]))
    images = index_images(root)
    frame = pd.DataFrame({"image_id": meta.DDI_file.str.replace(r"\.\w+$", "", regex=True),
                          "dx_raw": meta.disease, "dx": meta.disease.map(_ddi_dx),
                          "fitzpatrick": meta.skin_tone, "mel_binary": meta.malignant.astype(float)})
    frame["path"] = frame.image_id.map(images)
    frame["source"] = "ddi"
    frame["canonical_id"] = None
    skincon = list(root.rglob("annotations_ddi.csv"))
    if skincon:  # SkinCon clinical concepts (Daneshjou et al. 2022) that map one-to-one onto ours
        ann = pd.read_csv(skincon[0])
        ann = ann.assign(image_id=ann.ImageID.str.replace(r"\.\w+$", "", regex=True)).set_index("image_id")
        ok = ann["Do not consider this image"] == 0  # annotators flagged these as unusable
        for ours, theirs in SKINCON_TO_OURS.items():
            frame[f"c_{ours}"] = frame.image_id.map(ann[theirs].where(ok).astype(float))
    return _finish(frame, "ddi")


LOADERS = {
    "ham10000": load_ham10000,
    "isic2019": load_isic2019,
    "isic2020": load_isic2020,
    "bcn20000": load_bcn20000,
    "ph2": load_ph2,
    "derm7pt": load_derm7pt,
    "pad_ufes20": load_pad_ufes20,
    "ddi": load_ddi,
}
