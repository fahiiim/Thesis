"""Build auditable lesion-grouped splits from a HAM10000 metadata CSV."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from src.utils.data_v2 import CLASSES


def make_manifest(metadata, images, split_seed, duplicate_pairs=None):
    frame = pd.read_csv(metadata).loc[:, ["image_id", "lesion_id", "dx"]]
    if frame.isna().any().any() or frame.image_id.duplicated().any():
        raise ValueError("Metadata contains missing values or duplicate image IDs.")
    if set(frame.dx) != set(CLASSES):
        raise ValueError("Metadata must contain the seven HAM10000 classes.")
    frame = frame.sort_values("image_id").reset_index(drop=True)
    frame["filename"] = frame.image_id + ".jpg"
    parent = {lesion: lesion for lesion in frame.lesion_id.unique()}

    def root(lesion):
        while parent[lesion] != lesion:
            parent[lesion] = parent[parent[lesion]]
            lesion = parent[lesion]
        return lesion

    def join(left, right):
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    decoded_hashes = {}
    pixels = np.empty((len(frame), 224, 224, 3), dtype=np.uint8)
    for index, row in enumerate(frame.itertuples(index=False)):
        with Image.open(images / row.filename) as source:
            rgb = source.convert("RGB")
            digest = hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()
            pixels[index] = np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR))
        join(row.lesion_id, decoded_hashes.setdefault(digest, row.lesion_id))

    if duplicate_pairs is not None:
        by_image = frame.set_index("image_id").lesion_id.to_dict()
        pairs = pd.read_csv(duplicate_pairs, usecols=["image_id_a", "image_id_b"])
        for row in pairs.itertuples(index=False):
            if row.image_id_a in by_image and row.image_id_b in by_image:
                join(by_image[row.image_id_a], by_image[row.image_id_b])

    frame["group_id"] = frame.lesion_id.map(root)
    labels_per_group = frame.groupby("group_id").dx.nunique()
    if (labels_per_group != 1).any():
        raise ValueError("A lesion or duplicate group has conflicting labels. Resolve this in metadata.")
    groups = frame[["group_id", "dx"]].drop_duplicates()
    train, remainder = train_test_split(groups, test_size=0.30, stratify=groups.dx, random_state=split_seed)
    validation, test = train_test_split(
        remainder, test_size=0.50, stratify=remainder.dx, random_state=split_seed,
    )
    for name, partition in (("train", train), ("validation", validation), ("test", test)):
        frame.loc[frame.group_id.isin(partition.group_id), "split"] = name
    return frame, torch.from_numpy(pixels).permute(0, 3, 1, 2)
