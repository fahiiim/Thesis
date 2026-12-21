"""Phase 1: concept pseudo-labels from MONET (Kim et al., Nature Medicine 2024), calibrated on human labels.

    python -m scripts.pseudolabel_monet --registry data/registry --cache data/cache

1. Embed every cached image with MONET's image encoder and score each concept as
   cos(image, "skin image of <concept>") - cos(image, "skin image"), averaged over prompts.
2. Per concept, fit a logistic calibration on human-labelled *training* rows only
   (ISIC 2018 attribute-derived labels on HAM train rows, Derm7pt concept_train rows) and measure
   AUROC on a held-out half of those rows. External cohorts (PH2, Derm7pt test) are never used.
3. Write p_<concept> (calibrated probability) and pw_<concept> (confidence weight) to the manifest:
   pw = clip(2 * (AUROC - 0.5), 0, 1) * |2p - 1|. Concepts without human training labels get
   pw = 0.2 * |2p - 1| from a standardised score; they are reported as uncalibrated.

Needs ``transformers`` and the public MONET weights (Hugging Face ``suinleelab/monet``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.cache import open_cache
from src.data.registry import load_manifest, save_manifest
from src.data.schema import CONCEPTS
from src.training.common import Stopwatch, ledger_append, write_json

PROMPTS = {
    "pigment_network": ["pigment network", "reticular pigment network"],
    "atypical_pigment_network": ["atypical pigment network", "irregular thickened pigment network"],
    "negative_network": ["negative pigment network", "white reticular network"],
    "streaks": ["streaks", "pseudopods"],
    "irregular_streaks": ["irregular streaks", "irregular pseudopods at the periphery"],
    "dots_globules": ["dots and globules", "brown globules"],
    "irregular_dots_globules": ["irregular dots and globules", "irregularly distributed globules"],
    "milia_like_cysts": ["milia-like cysts", "white milia-like cysts"],
    "blue_whitish_veil": ["blue-whitish veil", "blue white veil"],
    "regression_structures": ["regression structures", "peppering and white scar-like areas"],
    "irregular_pigmentation": ["irregular blotches", "irregular hyperpigmentation"],
    "vascular_structures": ["blood vessels", "vascular structures"],
    "atypical_vascular": ["dotted vessels", "linear irregular vessels"],
    "arborizing_vessels": ["arborizing vessels", "branching telangiectasia"],
    "color_white": ["white color"],
    "color_red": ["red color", "erythema"],
    "color_light_brown": ["light brown color"],
    "color_dark_brown": ["dark brown color"],
    "color_blue_gray": ["blue-gray color"],
    "color_black": ["black color"],
}
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]


def _features(out):
    """transformers < 5 returns the projected embedding; >= 5 returns an output whose pooler_output holds it."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def embed_images(model, images, idx: np.ndarray, device, batch=128) -> np.ndarray:
    out = []
    for s in range(0, len(idx), batch):
        x = torch.from_numpy(np.asarray(images[np.sort(idx[s:s + batch])])).to(device).permute(0, 3, 1, 2).float() / 255
        order = np.argsort(np.argsort(idx[s:s + batch]))
        x = F.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        x = (x - CLIP_MEAN.to(device)) / CLIP_STD.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            e = _features(model.get_image_features(pixel_values=x)).float()
        out.append(F.normalize(e, dim=-1)[torch.as_tensor(order, device=device)].cpu())
        if (s // batch) % 50 == 0:
            print(f"  embedded {min(s + batch, len(idx))}/{len(idx)}", flush=True)
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_text(model, tokenizer, texts: list[str], device) -> np.ndarray:
    tok = tokenizer(texts, padding=True, return_tensors="pt").to(device)
    return F.normalize(_features(model.get_text_features(**tok)).float(), dim=-1).cpu().numpy()


def main(argv=None) -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from transformers import AutoProcessor, CLIPModel

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("data/registry"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--model", default="suinleelab/monet")
    p.add_argument("--revision", default="1d1efd0b8d61bde82cde22d2e93c28d73441f29e")  # pinned for reproducibility
    p.add_argument("--phase", default="phase1")
    args = p.parse_args(argv)
    device = torch.device("cuda:0")
    clock, status = Stopwatch(), "interrupted"
    try:
        model = CLIPModel.from_pretrained(args.model, revision=args.revision).to(device).eval()
        tokenizer = AutoProcessor.from_pretrained(args.model, revision=args.revision).tokenizer
        manifest = load_manifest(args.registry)
        images, _ = open_cache(args.cache)
        cidx = manifest.cache_idx.astype(int).to_numpy()
        uniq = np.unique(cidx)
        # Embeddings are stored with their cache indices, so images appended to the cache later
        # (ISIC 2019 after HAM10000) are embedded incrementally and never misaligned.
        emb_path = args.cache / "monet_embeddings.npz"
        have_idx, have_emb = np.zeros(0, np.int64), np.zeros((0, model.config.projection_dim), np.float32)
        if emb_path.exists():
            z = np.load(emb_path)
            have_idx, have_emb = z["cache_idx"], z["emb"]
        missing = np.setdiff1d(uniq, have_idx)
        if len(missing):
            new = embed_images(model, images, missing, device)
            have_idx, have_emb = np.concatenate([have_idx, missing]), np.concatenate([have_emb, new])
            order = np.argsort(have_idx)
            have_idx, have_emb = have_idx[order], have_emb[order]
            np.savez(emb_path, cache_idx=have_idx, emb=have_emb)
        emb = have_emb[np.searchsorted(have_idx, uniq)]
        assert np.array_equal(have_idx[np.searchsorted(have_idx, uniq)], uniq)
        pos = np.searchsorted(uniq, cidx)
        ref = embed_text(model, tokenizer, ["This is skin image"], device)[0]
        report = {}
        trainable = manifest.split.isin(["train", "concept_train"]).to_numpy()
        for concept in CONCEPTS:
            t = embed_text(model, tokenizer, [f"This is skin image of {q}" for q in PROMPTS[concept]], device)
            score = (emb @ t.T).mean(1) - emb @ ref
            s = score[pos]
            human = manifest.get(f"c_{concept}", pd.Series(np.nan, index=manifest.index)).to_numpy(float)
            lab = trainable & ~np.isnan(human)
            ys = human[lab] >= 0.5
            if lab.sum() >= 40 and 10 <= ys.sum() <= len(ys) - 10:
                rng = np.random.default_rng(0)
                fit = rng.random(lab.sum()) < 0.5
                clf = LogisticRegression().fit(s[lab][fit, None], ys[fit])
                auc = float(roc_auc_score(ys[~fit], clf.predict_proba(s[lab][~fit, None])[:, 1]))
                clf = LogisticRegression().fit(s[lab][:, None], ys)
                prob = clf.predict_proba(s[:, None])[:, 1]
                quality = float(np.clip(2 * (auc - 0.5), 0, 1))
                report[concept] = {"calibrated": True, "n_labels": int(lab.sum()), "heldout_auroc": auc}
            else:
                z = (s - s.mean()) / (s.std() + 1e-9)
                prob = 1 / (1 + np.exp(-2 * z))
                quality = 0.2
                report[concept] = {"calibrated": False, "n_labels": int(lab.sum())}
            manifest[f"p_{concept}"] = prob
            manifest[f"pw_{concept}"] = quality * np.abs(2 * prob - 1)
            print(concept, report[concept])
        save_manifest(manifest, args.registry)
        write_json(args.registry / "monet_report.json", report)
        status = "done"
    finally:
        ledger_append("monet_pseudolabels", args.phase, clock.seconds(), status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
