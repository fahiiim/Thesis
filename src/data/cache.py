"""Decode every unique image once into uint8 memmaps on disk.

Layout under ``cache_dir``:
    images_<S>.u8   (N, S, S, 3) uint8 RGB, aspect ratio squashed like the ISIC pipelines
    masks_<S>.u8    (N, S, S)    uint8 bit field: bit 0 lesion, bits 1-5 ISIC 2018 attributes,
                                  bit 6 prior lesion mask (written later by build_prior_masks)
    cache_index.csv  sha256 -> cache_idx, phash, original size, which mask bits were provided

Workers write straight into the memmaps, so host RAM stays small even for ISIC 2020.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.schema import CACHE_SIZE, ISIC18_ATTRIBUTES, MASK_BIT_LESION

Image.MAX_IMAGE_PIXELS = None


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def phash64(rgb: np.ndarray) -> int:
    """64-bit perceptual hash: DCT of a 32x32 grey thumbnail, sign of the 8x8 low band vs median."""
    from scipy.fft import dctn

    grey = np.asarray(Image.fromarray(rgb).convert("L").resize((32, 32), Image.Resampling.BILINEAR), np.float32)
    low = dctn(grey, norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">u8")[0])


def load_rgb(path: str, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(path) as img:
        original = img.size
        if img.format == "JPEG":
            img.draft("RGB", (size * 2, size * 2))  # fast DCT-domain downscale for huge JPEGs
        rgb = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR, reducing_gap=3.0)
    return np.asarray(rgb, np.uint8), original


def load_mask(path: str, size: int) -> np.ndarray:
    with Image.open(path) as img:
        m = img.convert("L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(m) > 127


def _work(job: tuple) -> dict:
    idx, path, mask_paths, image_file, mask_file, n, size = job
    images = np.memmap(image_file, np.uint8, "r+", shape=(n, size, size, 3))
    masks = np.memmap(mask_file, np.uint8, "r+", shape=(n, size, size))
    try:
        rgb, original = load_rgb(path, size)
    except Exception as exc:  # corrupt file: recorded, never silently dropped
        return {"cache_idx": idx, "error": f"{type(exc).__name__}: {exc}"}
    images[idx] = rgb
    bits = np.zeros((size, size), np.uint8)
    provided = 0
    for name, mpath in mask_paths.items():
        if not mpath or (isinstance(mpath, float) and np.isnan(mpath)):
            continue
        bit = MASK_BIT_LESION if name == "lesion" else ISIC18_ATTRIBUTES[name]
        bits |= (load_mask(mpath, size).astype(np.uint8) << bit)
        provided |= 1 << bit
    masks[idx] = bits
    images.flush()
    masks.flush()
    return {"cache_idx": idx, "phash": phash64(rgb), "orig_w": original[0], "orig_h": original[1],
            "mask_bits_provided": provided, "error": ""}


def hash_files(paths: list[str], workers: int) -> list[str]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(sha256_file, paths, chunksize=64))


def _with_mask_flags(out: pd.DataFrame) -> pd.DataFrame:
    bits = out.mask_bits_provided.fillna(0).astype(int)
    out["has_lesion_mask"] = (bits & (1 << MASK_BIT_LESION)) > 0
    attr_bits = sum(1 << b for b in ISIC18_ATTRIBUTES.values())
    out["has_attr_masks"] = (bits & attr_bits) == attr_bits
    return out


def build_cache(rows: pd.DataFrame, cache_dir: Path, size: int = CACHE_SIZE, workers: int | None = None,
                rebuild: bool = False) -> pd.DataFrame:
    """``rows`` needs path, sha256, lesion_mask_path and attr_<name>_path columns.

    Append-only: images already in the cache keep their ``cache_idx`` (and their CSM-v2 prior bit), new
    images are written after them. So adding a dataset later (e.g. ISIC 2019 after HAM10000) never
    renumbers or rewrites data that running jobs may be reading. ``rebuild=True`` starts from scratch.
    Returns rows with ``cache_idx``, ``phash`` and mask availability columns added.
    """
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_file, mask_file = cache_dir / f"images_{size}.u8", cache_dir / f"masks_{size}.u8"
    index_file = cache_dir / "cache_index.csv"
    existing = pd.read_csv(index_file) if index_file.exists() and not rebuild else None
    unique = rows.drop_duplicates("sha256").reset_index(drop=True)[["sha256", "path"]]
    if existing is not None:
        unique = unique[~unique.sha256.isin(set(existing.sha256))].reset_index(drop=True)
    n_old = 0 if existing is None else len(existing)
    unique["cache_idx"] = n_old + np.arange(len(unique))
    n = n_old + len(unique)
    # Masks for one image may come from several rows (HAM10000 + ISIC 2018 share ISIC ids).
    mask_cols = ["lesion_mask_path"] + [f"attr_{a}_path" for a in ISIC18_ATTRIBUTES]
    for col in mask_cols:
        if col not in rows:
            rows[col] = np.nan
    if len(unique):
        print(f"  caching {len(unique)} new images (cache already holds {n_old})", flush=True)
        if existing is None:
            np.memmap(image_file, np.uint8, "w+", shape=(n, size, size, 3)).flush()
            np.memmap(mask_file, np.uint8, "w+", shape=(n, size, size)).flush()
        else:  # grow the files in place; existing bytes and open mappings stay valid
            for f, per in ((image_file, size * size * 3), (mask_file, size * size)):
                with open(f, "r+b") as fh:
                    fh.truncate(n * per)
        first_mask = rows.groupby("sha256")[mask_cols].first()
        jobs = []
        for rec in unique.itertuples(index=False):
            m = first_mask.loc[rec.sha256]
            mask_paths = {"lesion": m.lesion_mask_path, **{a: m[f"attr_{a}_path"] for a in ISIC18_ATTRIBUTES}}
            jobs.append((rec.cache_idx, rec.path, mask_paths, str(image_file), str(mask_file), n, size))
        results = []
        with ProcessPoolExecutor(workers) as pool:
            for i, res in enumerate(pool.map(_work, jobs, chunksize=16)):
                results.append(res)
                if (i + 1) % 2000 == 0 or i + 1 == len(jobs):
                    print(f"  cached {i + 1}/{len(jobs)} images", flush=True)
        added = unique.merge(pd.DataFrame(results), on="cache_idx")
        index = added if existing is None else pd.concat([existing, added], ignore_index=True)
        tmp = index_file.with_suffix(".tmp")
        index.to_csv(tmp, index=False)
        os.replace(tmp, index_file)
        meta_tmp = cache_dir / "cache_meta.tmp"
        meta_tmp.write_text(f"n={n}\nsize={size}\n")
        os.replace(meta_tmp, cache_dir / "cache_meta.txt")  # readers see the new size only once complete
    else:
        print(f"  all {len(rows.sha256.unique())} images already cached", flush=True)
        index = existing
    out = rows.merge(index.drop(columns=["path"]), on="sha256", how="left")
    return _with_mask_flags(out)


def open_cache(cache_dir: Path, mode: str = "r") -> tuple[np.memmap, np.memmap]:
    meta = dict(line.split("=") for line in (cache_dir / "cache_meta.txt").read_text().split())
    n, size = int(meta["n"]), int(meta["size"])
    images = np.memmap(cache_dir / f"images_{size}.u8", np.uint8, mode, shape=(n, size, size, 3))
    masks = np.memmap(cache_dir / f"masks_{size}.u8", np.uint8, mode, shape=(n, size, size))
    return images, masks
