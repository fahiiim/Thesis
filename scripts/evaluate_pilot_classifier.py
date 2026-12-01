"""Compare pilot checkpoints and fit a melanoma decision on validation data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
import torch

from scripts.train_rtx5070 import DEVICE, ImageBatches, evaluate, write_json
from src.models.swin_classifier import EnhancedSwinTransformer
from src.utils.data_v2 import CLASSES


LOGIT_COLUMNS = [f"logit_{name}" for name in CLASSES]
MEL = CLASSES.index("mel")


def validation_logits(run, validation):
    config = json.loads((run / "run_config.json").read_text())
    directory = Path(config["images"])
    images = []
    for filename in validation.filename:
        with Image.open(directory / filename) as source:
            images.append(np.asarray(source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))
    batches = ImageBatches(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2), validation)
    model = EnhancedSwinTransformer(checkpoint_path=str(run / "best.pth")).to(DEVICE, memory_format=torch.channels_last)
    return evaluate(model, batches, "validation", 24)


def melanoma_margin(logits):
    return logits[:, MEL] - logsumexp(np.delete(logits, MEL, axis=1), axis=1)


def decision_summary(actual, positive):
    truth = actual == MEL
    return {"sensitivity": float(positive[truth].mean()),
            "specificity": float((~positive[~truth]).mean()),
            "true_positives": int((positive & truth).sum()), "melanoma_images": int(truth.sum()),
            "false_positives": int((positive & ~truth).sum()), "non_melanoma_images": int((~truth).sum())}


def scores(actual, predicted):
    confusion = confusion_matrix(actual, predicted, labels=np.arange(len(CLASSES)))
    recall = confusion.diagonal() / confusion.sum(1)
    return np.asarray([np.mean(actual == predicted), recall.mean(),
                       f1_score(actual, predicted, labels=np.arange(len(CLASSES)), average="macro", zero_division=0),
                       recall[MEL]])


def group_bootstrap(frame, actual, before, after):
    groups = [np.flatnonzero(frame.group_id.to_numpy() == key) for key in frame.group_id.unique()]
    classes = [actual[indices[0]] for indices in groups]
    pooled = [[indices for group_class, indices in zip(classes, groups) if group_class == c] for c in range(len(CLASSES))]
    generator = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        idx = np.concatenate([by_class[j] for by_class in pooled for j in generator.integers(len(by_class), size=len(by_class))])
        draws.append(scores(actual[idx], after[idx]) - scores(actual[idx], before[idx]))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    changes = scores(actual, after) - scores(actual, before)
    return {metric: {"delta": float(point), "ci95": [float(a), float(b)]}
            for metric, point, a, b in zip(("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall"), changes, lo, hi)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    source = args.baseline / "split_manifest.csv"
    if source.read_bytes() != (args.candidate / "split_manifest.csv").read_bytes():
        raise ValueError("The baseline and candidate must use the same source manifest.")
    manifest = pd.read_csv(source)
    if (manifest.groupby("group_id").split.nunique() != 1).any():
        raise ValueError("A lesion group spans multiple partitions.")
    validation = manifest[manifest.split == "validation"].reset_index(drop=True)
    val_labels = validation.dx.map(CLASSES.index).to_numpy()
    expected_test = manifest[manifest.split == "test"].set_index("image_id").sort_index()
    test_labels = expected_test.dx.map(CLASSES.index).to_numpy()
    output = args.candidate / "classifier_comparison"
    output.mkdir(exist_ok=False)
    details = {}
    raw_decisions = []
    for name, run in (("baseline", args.baseline), ("candidate", args.candidate)):
        val_report, val_logits = validation_logits(run, validation)
        val_score = melanoma_margin(val_logits)
        fpr, tpr, thresholds = roc_curve(val_labels == MEL, val_score, drop_intermediate=False)
        valid = np.flatnonzero(fpr <= 0.10)
        threshold = thresholds[valid[np.argmax(tpr[valid])]]
        test = pd.read_csv(run / "test_predictions.csv").set_index("image_id").sort_index()
        if not test[["group_id", "dx"]].equals(expected_test[["group_id", "dx"]]):
            raise ValueError("Test predictions do not match the frozen manifest.")
        logits = test[LOGIT_COLUMNS].to_numpy()
        raw = logits.argmax(1)
        raw_decisions.append(raw)
        margins = melanoma_margin(logits)
        labels = np.asarray(CLASSES)
        confusion = confusion_matrix(test_labels, raw, labels=np.arange(len(CLASSES)))
        pd.DataFrame(confusion, index=labels, columns=labels).rename_axis("reference").to_csv(output / f"{name}_confusion.csv")
        details[name] = {
            "run": str(run), "validation": val_report,
            "test_argmax": json.loads((run / "test_metrics.json").read_text()),
            "test_melanoma_auc": float(roc_auc_score(test_labels == MEL, margins)),
            "test_argmax_melanoma": decision_summary(test_labels, raw == MEL),
            "test_top2_melanoma_recall": float(np.any(logits[test_labels == MEL].argsort(1)[:, -2:] == MEL, axis=1).mean()),
            "validation_threshold": float(threshold) if np.isfinite(threshold) else None,
            "validation_threshold_decision": decision_summary(val_labels, val_score >= threshold),
            "test_threshold_decision": decision_summary(test_labels, margins >= threshold),
        }
    details["test_paired_difference"] = group_bootstrap(expected_test, test_labels, *raw_decisions)
    # The balanced-softmax output is class-balanced by design. A scalar prior
    # offset offers a separate, validation-selected accuracy operating point.
    train_prior = manifest[manifest.split == "train"].dx.value_counts(normalize=True).reindex(CLASSES).to_numpy()
    log_prior = np.log(train_prior)
    candidates = []
    for strength in np.linspace(0, 1, 9):
        adjustment = strength * log_prior
        measured = scores(val_labels, (val_logits + adjustment).argmax(1))
        candidates.append((float(strength), measured))
    required_accuracy = details["baseline"]["validation"]["accuracy"]
    eligible = [item for item in candidates if item[1][0] >= required_accuracy]
    if eligible:
        strength, validation_policy = max(eligible, key=lambda item: (item[1][1], item[1][0]))
    else:
        strength, validation_policy = max(candidates, key=lambda item: (item[1][0], item[1][1]))
    prediction = (logits + strength * log_prior).argmax(1)
    details["candidate_prior_policy"] = {
        "selection": "Maximize validation balanced accuracy subject to baseline validation accuracy, or maximize accuracy if infeasible.",
        "selected_strength": strength, "baseline_validation_accuracy_target_met": bool(eligible),
        "validation": dict(zip(("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall"), validation_policy.tolist())),
        "test": dict(zip(("accuracy", "balanced_accuracy", "macro_f1", "melanoma_recall"), scores(test_labels, prediction).tolist())),
        "test_melanoma": decision_summary(test_labels, prediction == MEL),
    }
    details["decision_protocol"] = "Maximize validation melanoma sensitivity among thresholds with >=90% validation specificity."
    write_json(output / "comparison.json", details)
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
