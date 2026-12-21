"""Training protocols and their leakage-safe evaluation sets, derived from the global manifest."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.schema import CONCEPTS, LABEL_SPACES

EXTERNAL_DATASETS = ("isic2019", "bcn20000", "isic2020", "ph2", "derm7pt", "pad_ufes20", "ddi")


@dataclass
class ProtocolSpec:
    name: str                       # "ham" or "isic19"
    dataset: str                    # training dataset
    label_space: str                # "ham7" or "dx8"
    holdout_source: str | None = None   # leave-one-source-out (ISIC 2019: ham, bcn, msk)
    use_concept_train: bool = False     # add Derm7pt concept_train rows (concept loss only)
    label_permutation_seed: int | None = None  # label-randomisation sanity check

    @property
    def classes(self) -> list[str]:
        return LABEL_SPACES[self.label_space]


@dataclass
class ProtocolData:
    spec: ProtocolSpec
    rows: pd.DataFrame                 # manifest rows used by this protocol, with 'y' and 'part'
    parts: dict[str, np.ndarray] = field(default_factory=dict)  # part -> row positions

    def labels(self) -> np.ndarray:
        return self.rows.y.to_numpy()


PROTOCOLS = {
    "ham": ProtocolSpec("ham", "ham10000", "ham7"),
    "isic19": ProtocolSpec("isic19", "isic2019", "dx8"),
}


def build_protocol(manifest: pd.DataFrame, spec: ProtocolSpec) -> ProtocolData:
    classes = spec.classes
    m = manifest.copy()
    m["y"] = m.dx.map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)
    own = m[m.dataset == spec.dataset]
    if spec.holdout_source:
        held = own.source.str.startswith(spec.holdout_source)
        if not held.any():
            raise ValueError(f"No {spec.dataset} rows with source '{spec.holdout_source}'.")
        trainable = own[~held]
    else:
        held, trainable = pd.Series(False, index=own.index), own
    parts: dict[str, pd.Index] = {}
    for part in ("train", "val", "cal", "test"):
        parts[part] = trainable.index[(trainable.split == part) & (trainable.y >= 0)]
    fitted_groups = set(m.loc[parts["train"].union(parts["val"]).union(parts["cal"]), "group_id"])
    # Concept supervision from outside this protocol's dataset: Derm7pt train/valid ("concept_train") and
    # expert ISIC 2018 attribute masks on images that another training dataset puts in its *train* split
    # (for HAM10000 these are ISIC 2019 MSK/archive images). Those groups are removed from the external
    # sets for every model of the protocol, so black-box and SCOPE runs are scored on identical images.
    attr = m.get("has_attr_masks", pd.Series(False, index=m.index)).fillna(False).astype(bool)
    borrowed = m[attr & (m.split == "train") & (m.dataset != spec.dataset) & ~m.group_id.isin(fitted_groups)]
    concept_rows = m.index[m.split == "concept_train"].union(borrowed.index)
    concept_groups = set(m.loc[concept_rows, "group_id"])
    if spec.holdout_source:
        hold_rows = own[held & ~own.group_id.isin(fitted_groups) & (own.y >= 0)]
        parts[f"holdout_{spec.holdout_source}"] = hold_rows.index
    # External sets: any image whose group never touched this protocol's fitted splits.
    for dataset in EXTERNAL_DATASETS:
        if dataset == spec.dataset:
            continue
        ext = m[(m.dataset == dataset) & ~m.group_id.isin(fitted_groups | concept_groups)]
        if dataset == "derm7pt":
            ext = ext[ext.official_split == "test"]
        if dataset == "isic2019" and spec.dataset == "ham10000":
            # ISIC 2019 HAM rows are HAM10000 itself; only BCN/MSK rows are external.
            for source in ("bcn", "msk"):
                sub = ext[ext.source == source]
                if len(sub):
                    parts[f"ext_isic2019_{source}"] = sub.index
            continue
        if len(ext):
            parts[f"ext_{dataset}"] = ext.index
    if spec.use_concept_train:
        parts["concept_train"] = concept_rows
    used = pd.Index(sorted(set().union(*[set(v) for v in parts.values()])))
    rows = m.loc[used].copy()
    if "concept_train" in parts:  # concept-only rows: never a class label for this protocol's classifier
        rows.loc[rows.index.isin(parts["concept_train"]), "y"] = -1
    if spec.label_permutation_seed is not None:
        tr = rows.index.isin(parts["train"])
        rng = np.random.default_rng(spec.label_permutation_seed)
        rows.loc[tr, "y"] = rng.permutation(rows.loc[tr, "y"].to_numpy())
    rows = rows.reset_index().rename(columns={"index": "manifest_row"})
    pos = pd.Series(np.arange(len(rows)), index=rows.manifest_row)
    return ProtocolData(spec, rows, {k: pos.loc[v].to_numpy() for k, v in parts.items()})


def concept_targets(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(N, K) targets in [0, 1] and (N, K) weights; NaN targets get weight 0.

    Pseudo-label columns ``p_<concept>`` / ``pw_<concept>`` (from MONET, Phase 1) are used
    where no human label exists.
    """
    n, k = len(rows), len(CONCEPTS)
    target, weight = np.zeros((n, k), np.float32), np.zeros((n, k), np.float32)
    for j, name in enumerate(CONCEPTS):
        human = rows.get(f"c_{name}", pd.Series(np.nan, index=rows.index)).to_numpy(float)
        have = ~np.isnan(human)
        target[have, j], weight[have, j] = human[have], 1.0
        if f"p_{name}" in rows:
            pseudo = rows[f"p_{name}"].to_numpy(float)
            pw = rows.get(f"pw_{name}", pd.Series(1.0, index=rows.index)).to_numpy(float)
            use = ~have & ~np.isnan(pseudo)
            target[use, j], weight[use, j] = pseudo[use], np.nan_to_num(pw[use])
    return target, weight
