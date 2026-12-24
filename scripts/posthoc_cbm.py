"""Post-hoc concept bottleneck model (PCBM; Yuksekgonul et al., ICLR 2023) on a frozen black-box backbone.

    python -m scripts.posthoc_cbm --blackbox-run runs/phase2/bb-swin-ham-s1 --out runs/phase2/posthoc-cbm-swin-ham

Steps:
1. Embed every protocol image once with the selected black-box checkpoint, using the pooled backbone features
   from the eval transform. The result is cached in ``features.npz``.
2. Learn one concept activation vector (CAV) per concept with a linear SVM on the training rows that have a
   concept label. Human labels are used where present, otherwise confidence-weighted MONET pseudo-labels. C is
   chosen per concept on validation concept AUROC.
3. Score concepts as signed distances to the CAV hyperplanes, as in the official code:
   (f . v + b) / ||v||.
4. Fit an interpretable sparse classifier on the standardised concept scores: elastic-net logistic regression
   with l1_ratio 0.99, as the official code uses. Classes are balanced, as every model here handles class
   imbalance. Its strength is chosen on validation balanced accuracy.

The outputs mirror a training run: preds_<part>.parquet, metrics.json (with concept AUROC against human
labels) and done.json. Only step 1 uses the GPU (seconds), and it is charged to the ledger.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.train import DEVICE, human_concept_mask, save_predictions
from src.data.augment import AugConfig, prepare
from src.data.cache import open_cache
from src.data.loader import MemmapLoader
from src.data.protocols import PROTOCOLS, ProtocolSpec, build_protocol, concept_targets
from src.data.registry import load_manifest
from src.data.schema import CONCEPTS
from src.models.scope import build_model
from src.training.common import (ROOT, Stopwatch, classification_metrics, concept_auroc, env_info, file_sha256,
                                 ledger_append, write_json)

SVM_C = (1e-3, 1e-2, 1e-1)
CLS_ALPHA = (1.0, 3.0, 10.0, 30.0, 100.0)  # elastic-net strength (scikit-learn >= 1.8: alpha = 1 / C)


@torch.inference_mode()
def embed(model, loader, idx: np.ndarray, batch_size: int, aug_cfg: AugConfig) -> np.ndarray:
    model.eval()
    gen = torch.Generator(DEVICE).manual_seed(0)
    feats = []
    for batch in loader.iterate(idx, batch_size):
        x, _, _ = prepare(batch.images, batch.masks, False, aug_cfg, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            grid = model.backbone(x)
        feats.append(grid.float().mean((2, 3)))
    return torch.cat(feats).cpu().numpy()


def learn_cavs(f_tr, t_tr, w_tr, f_va, t_va, w_va, log) -> tuple[np.ndarray, np.ndarray, dict]:
    from sklearn.metrics import roc_auc_score
    from sklearn.svm import LinearSVC

    def fit(x, y, w, c):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # liblinear convergence chatter at the smallest C
            return LinearSVC(C=c, class_weight="balanced", max_iter=20000).fit(x, y, sample_weight=w)

    k = t_tr.shape[1]
    cavs, bias, info = np.zeros((k, f_tr.shape[1])), np.zeros(k), {}
    rng = np.random.default_rng(0)
    for j, name in enumerate(CONCEPTS):
        tr, va = w_tr[:, j] > 0, w_va[:, j] > 0
        y_tr, y_va = t_tr[tr, j] >= 0.5, t_va[va, j] >= 0.5
        if tr.sum() < 20 or y_tr.sum() < 5 or (~y_tr).sum() < 5:
            info[name] = {"status": "too few labelled examples", "n_train": int(tr.sum())}
            continue
        x, y, w = f_tr[tr], y_tr, w_tr[tr, j]
        if va.sum() >= 10 and 5 <= y_va.sum() < len(y_va) - 5:  # select C on the validation split
            sel_x, sel_y, sel_w, fit_x, fit_y, fit_w, where = f_va[va], y_va, w_va[va, j], x, y, w, "val"
        else:  # no validation labels for this concept: hold out 20% of the labelled training rows
            hold = rng.random(len(y)) < 0.2
            sel_x, sel_y, sel_w, fit_x, fit_y, fit_w = x[hold], y[hold], w[hold], x[~hold], y[~hold], w[~hold]
            where = "held-out train"
        aucs = {c: float(roc_auc_score(sel_y, fit(fit_x, fit_y, fit_w, c).decision_function(sel_x), sample_weight=sel_w))
                for c in SVM_C}
        c = max(aucs, key=aucs.get)
        svm = fit(x, y, w, c)  # refit on every labelled training row
        cavs[j], bias[j] = svm.coef_[0], svm.intercept_[0]
        info[name] = {"C": c, "selection_auroc": aucs[c], "selected_on": where, "n_train": int(tr.sum()),
                      "n_pos": int(y_tr.sum())}
        log.info(f"CAV {name:<28} C={c:g} AUROC {aucs[c]:.3f} on {where} ({int(y_tr.sum())}/{int(tr.sum())} positive)")
    return cavs, bias, info


def concept_scores(f: np.ndarray, cavs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(cavs, axis=1)
    norms[norms == 0] = 1.0
    return (f @ cavs.T + bias) / norms


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--blackbox-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", default="adhoc")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        print(f"{out} is complete; skipping.")
        return 0
    log = logging.getLogger("pcbm")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(out / "pcbm.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)

    cfg = yaml.safe_load((args.blackbox_run / "config.yaml").read_text())
    if cfg["model"]["type"] != "blackbox" or not (args.blackbox_run / "done.json").exists():
        raise SystemExit(f"{args.blackbox_run} is not a finished black-box run.")
    base = PROTOCOLS[cfg["data"]["protocol"]]
    spec = ProtocolSpec(base.name, base.dataset, base.label_space, cfg["data"].get("holdout_source"),
                        use_concept_train=True)  # attribute-labelled images train the CAVs
    data = build_protocol(load_manifest(ROOT / cfg["data"]["registry"]), spec)
    rows, parts, classes = data.rows, dict(data.parts), spec.classes
    ctarget, cweight = concept_targets(rows)
    human = human_concept_mask(rows)
    aug_cfg = AugConfig(**cfg.get("aug", {}))
    # Empty parts are skipped: on ISIC 2019 the attribute-labelled ISIC 2018 images already lie inside the protocol's
    # splits, so ``concept_train`` is empty and their concept labels reach the CAVs through ``train``.
    internal = {k: v for k, v in parts.items() if not k.startswith("ext_") and len(v)}

    feat_file, gpu_s = out / "features.npz", 0.0
    if feat_file.exists():
        cached = np.load(feat_file)
        feats = {k: cached[k] for k in internal}
    else:
        clock = Stopwatch()
        status = "failed"
        try:
            images, masks = open_cache(ROOT / cfg["data"]["cache"])
            loader = MemmapLoader(images, masks, rows.cache_idx.to_numpy(), rows.y.to_numpy(), ctarget, cweight, DEVICE)
            model = build_model(cfg["model"], len(classes), len(CONCEPTS)).to(DEVICE, memory_format=torch.channels_last)
            state = torch.load(args.blackbox_run / "best.pth", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            feats = {k: embed(model, loader, v, args.batch_size, aug_cfg) for k, v in internal.items()}
            np.savez(feat_file, **feats)
            status = "done"
        finally:
            gpu_s = clock.seconds()
            ledger_append(out.name + "-embed", args.phase, gpu_s, status)
        del model
        torch.cuda.empty_cache()
    log.info("features: " + ", ".join(f"{k} {v.shape}" for k, v in feats.items()))

    # ---------------------------------------------------------------- concept bank (CAVs)
    tr_idx = np.concatenate([parts["train"], parts.get("concept_train", np.array([], int))])
    f_tr = np.concatenate([feats["train"], feats["concept_train"]]) if "concept_train" in feats else feats["train"]
    cavs, bias, cav_info = learn_cavs(f_tr, ctarget[tr_idx], cweight[tr_idx], feats["val"],
                                      ctarget[parts["val"]], cweight[parts["val"]], log)
    active = np.linalg.norm(cavs, axis=1) > 0
    scores = {k: concept_scores(v, cavs, bias) for k, v in feats.items()}

    # ---------------------------------------------------------------- sparse interpretable classifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    y = rows.y.to_numpy()
    scaler = StandardScaler().fit(scores["train"][:, active])
    z = {k: scaler.transform(v[:, active]) for k, v in scores.items()}
    best = (-1.0, None)
    for alpha in CLS_ALPHA:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(alpha=alpha, l1_ratio=0.99, solver="saga", max_iter=5000,
                                     class_weight="balanced").fit(z["train"], y[parts["train"]])
        bacc = balanced_accuracy_score(y[parts["val"]], clf.predict(z["val"]))
        log.info(f"classifier alpha={alpha:g}: val balanced accuracy {bacc:.4f}, non-zero weights "
                 f"{int((clf.coef_ != 0).sum())}/{clf.coef_.size}")
        if bacc > best[0]:
            best = (bacc, clf)
    val_best, clf = best

    results = {"classifier_alpha": float(clf.alpha), "concepts_used": [c for c, a in zip(CONCEPTS, active) if a],
               "nonzero_weights": int((clf.coef_ != 0).sum()), "cavs": cav_info}
    for part, idx in internal.items():
        if part == "concept_train":
            continue
        logits = clf.decision_function(z[part])
        pred = {"logits": logits, "concept_logits": scores[part]}
        save_predictions(out / f"preds_{part}.parquet", rows, idx, pred, classes)
        results[part] = classification_metrics(logits, y[idx], classes)
        results[part]["concept_auroc_human"] = concept_auroc(scores[part], ctarget[idx], cweight[idx], CONCEPTS,
                                                             human[idx])
    np.savez(out / "pcbm.npz", cavs=cavs, bias=bias, active=active, coef=clf.coef_, intercept=clf.intercept_,
             scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
    write_json(out / "metrics.json", results)
    write_json(out / "done.json", {"gpu_hours_this_attempt": gpu_s / 3600, "blackbox_run": str(args.blackbox_run),
                                   "blackbox_best_sha256": file_sha256(args.blackbox_run / "best.pth"),
                                   "env": env_info(), "test": results.get("test", {}), "val_best": val_best})
    log.info(f"Done. Val balanced accuracy {val_best:.4f}; test {results['test']['balanced_accuracy']:.4f}; "
             f"test concept AUROC (human labels) {results['test']['concept_auroc_human']['mean']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
