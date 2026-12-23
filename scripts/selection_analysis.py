"""Compare checkpoint-selection rules on split halves of the validation set (CPU; test is never read).

Each training run stores the validation logits of both candidates (raw and EMA weights) after every epoch in
``val_epochs.npz``. For R random 50/50 splits of val by lesion group, every rule picks a checkpoint on half A
and is scored by balanced accuracy on half B. A rule that chases noise shows a large A-minus-B optimism and
a lower B score.

Rules:
  best_bal_acc   highest balanced accuracy over all (epoch, candidate) pairs (the Phase 1 rule)
  best_auroc     highest macro one-vs-rest AUROC
  best_bal_nll   lowest class-balanced NLL (a smooth proper score; the balanced-softmax training target)
  final_ema      the EMA weights after the last epoch (no selection)

    python -m scripts.selection_analysis runs/phase1/hpo-scope-swin-*
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def bal_acc(z: np.ndarray, y: np.ndarray) -> float:
    pred = z.argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def macro_auroc(z: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    p = _softmax(z)
    return float(np.mean([roc_auc_score(y == c, p[:, c]) for c in np.unique(y) if 0 < (y == c).sum() < len(y)]))


def bal_nll(z: np.ndarray, y: np.ndarray) -> float:
    logp = np.log(np.clip(_softmax(z)[np.arange(len(y)), y], 1e-12, 1))
    return float(-np.mean([logp[y == c].mean() for c in np.unique(y)]))


RULES = {"best_bal_acc": (bal_acc, max), "best_auroc": (macro_auroc, max), "best_bal_nll": (bal_nll, min)}


def analyse(path: Path, repeats: int, seed: int) -> list[dict]:
    data = np.load(path)
    y, group = data["y"], data["group"]
    keys = sorted(k for k in data.files if k.startswith(("raw_e", "ema_e")))
    logits = {k: data[k] for k in keys}
    final = max(k for k in keys if k.startswith("ema_e"))
    rng = np.random.default_rng(seed)
    groups = np.unique(group)
    out = []
    for r in range(repeats):
        in_a = np.isin(group, rng.choice(groups, size=len(groups) // 2, replace=False))
        a, b = in_a, ~in_a
        if len(np.unique(y[a])) < len(np.unique(y)) or len(np.unique(y[b])) < len(np.unique(y)):
            continue  # a half without some class cannot score balanced accuracy for it
        picks = {"final_ema": final}
        for name, (fn, best) in RULES.items():
            scores = {k: fn(z[a], y[a]) for k, z in logits.items()}
            picks[name] = best(scores, key=scores.get)
        for name, k in picks.items():
            out.append({"run": path.parent.name, "rule": name, "repeat": r, "pick": k,
                        "score_a": bal_acc(logits[k][a], y[a]), "score_b": bal_acc(logits[k][b], y[b])})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args(argv)
    rows = []
    for r in args.runs:
        path = Path(r) / "val_epochs.npz"
        if path.exists():
            rows += analyse(path, args.repeats, args.seed)
    if not rows:
        print("no run has val_epochs.npz")
        return 1
    frame = pd.DataFrame(rows)
    frame["optimism"] = frame.score_a - frame.score_b
    per_run = frame.groupby(["run", "rule"]).score_b.mean().unstack()
    print("Held-out-half balanced accuracy (mean over splits):")
    print(per_run.round(4).to_string())
    summary = frame.groupby("rule").agg(score_b=("score_b", "mean"), optimism=("optimism", "mean"))
    print("\nAll runs:")
    print(summary.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
