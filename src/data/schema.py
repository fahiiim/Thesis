"""Label spaces, concept vocabulary and dataset constants shared by every phase."""

from __future__ import annotations

# Diagnostic label space. HAM10000 uses the first seven; ISIC 2019 adds SCC.
DX8 = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "scc"]
HAM7 = DX8[:7]
LABEL_SPACES = {"ham7": HAM7, "dx8": DX8}

# Official image counts, used by the Phase 0 audit to detect incomplete downloads.
EXPECTED_COUNTS = {
    "ham10000": 10015,
    "isic2019": 25331,
    "isic2018_task1": 2594,
    "isic2020": 33126,
    "bcn20000": 18946,
    "ph2": 200,
    "derm7pt": 1011,
    "pad_ufes20": 2298,
    "ddi": 656,
}

# Datasets whose images may be used for classifier training (all others are external-only).
TRAINING_DATASETS = ("ham10000", "isic2019")

# Dermoscopic concept vocabulary used by SCOPE and the concept metrics.
CONCEPTS = [
    "pigment_network",            # 0  any network (ISIC18 T2, Derm7pt, PH2)
    "atypical_pigment_network",   # 1
    "negative_network",           # 2  ISIC18 T2
    "streaks",                    # 3  any streaks
    "irregular_streaks",          # 4
    "dots_globules",              # 5  any dots/globules
    "irregular_dots_globules",    # 6
    "milia_like_cysts",           # 7  ISIC18 T2
    "blue_whitish_veil",          # 8
    "regression_structures",      # 9
    "irregular_pigmentation",     # 10 blotches
    "vascular_structures",        # 11 any vessels
    "atypical_vascular",          # 12 dotted / linear irregular
    "arborizing_vessels",         # 13 BCC
    "color_white",                # 14
    "color_red",                  # 15
    "color_light_brown",          # 16
    "color_dark_brown",           # 17
    "color_blue_gray",            # 18
    "color_black",                # 19
]
CONCEPT_INDEX = {name: i for i, name in enumerate(CONCEPTS)}

# ISIC 2018 Task 2 pixel attributes -> (mask bit, concept). Bit 0 is the lesion mask.
ISIC18_ATTRIBUTES = {
    "pigment_network": 1,
    "negative_network": 2,
    "streaks": 3,
    "milia_like_cyst": 4,
    "globules": 5,
}
ISIC18_ATTR_TO_CONCEPT = {
    "pigment_network": "pigment_network",
    "negative_network": "negative_network",
    "streaks": "streaks",
    "milia_like_cyst": "milia_like_cysts",
    "globules": "dots_globules",
}
MASK_BIT_LESION = 0
MASK_BIT_PRIOR = 6  # CSM-v2 / segmenter prior lesion mask (Phase 1)

CACHE_SIZE = 256
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
