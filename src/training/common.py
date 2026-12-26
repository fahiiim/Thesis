"""Shared utilities for training and evaluation jobs: config, metrics, EMA, telemetry, ledger."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def ensure_c_compiler() -> None:
    """torch.compile (Triton) needs a C compiler. Without a system gcc/clang, use the user-space
    zig-based toolchain that scripts/setup_env.sh builds in .toolchain/ (no root needed)."""
    import shutil

    if os.environ.get("CC") or any(shutil.which(c) for c in ("gcc", "cc", "clang")):
        return
    local = ROOT / ".toolchain" / "bin" / "cc"
    if local.exists():
        os.environ["CC"] = str(local)


ensure_c_compiler()
# Persistent compile caches (the defaults live in /tmp, which a reboot clears): a cache hit turns a
# ~13 min Swin V2-B compile into well under a minute for every later run with the same graph.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache" / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))
LEDGER = ROOT / "runs" / "ledger.csv"
GPU_BUDGET_HOURS = 60.0


# ----------------------------------------------------------------------------- config
def deep_update(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for parent in reversed(cfg.pop("inherit", []) if isinstance(cfg.get("inherit"), list) else
                           ([cfg.pop("inherit")] if cfg.get("inherit") else [])):
        cfg = deep_update(load_config((Path(path).parent / parent).resolve()), cfg)
    return deep_update(cfg, overrides or {})


def set_dotted(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def write_json(path: Path, value) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=_json_default, allow_nan=True) + "\n")
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def atomic_torch_save(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- metrics
SELECT_SIGN = {"balanced_nll": -1.0, "balanced_accuracy": 1.0}  # selection maximises sign * metric


def selection_score(metrics: dict, metric: str) -> float:
    """Checkpoint-selection score, higher is better; NaN scores lose. Frozen rule (2026-12-23): the lowest
    class-balanced validation NLL over epochs x {raw, EMA}; Phase 1 tuning runs used balanced accuracy."""
    value = metrics.get(metric)
    if value is None or not np.isfinite(value):
        return -np.inf
    return SELECT_SIGN[metric] * float(value)


def classification_metrics(logits: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

    keep = y >= 0
    logits, y = logits[keep], y[keep]
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float64), 1).numpy()
    pred = probs.argmax(1)
    present = np.unique(y)
    out = {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(present) > 1 else float("nan"),
           "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
           "per_class_recall": {classes[c]: float((pred[y == c] == c).mean()) for c in present},
           "per_class_n": {classes[c]: int((y == c).sum()) for c in present}}
    aucs = {}
    for c in present:
        if 0 < (y == c).sum() < len(y):
            aucs[classes[c]] = float(roc_auc_score(y == c, probs[:, c]))
    out["per_class_auroc"] = aucs
    # class-balanced NLL: mean over classes of the per-class mean NLL (the checkpoint-selection score)
    logp = np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))
    out["balanced_nll"] = float(-np.mean([logp[y == c].mean() for c in present])) if len(y) else float("nan")
    out["macro_auroc_ovr"] = float(np.mean(list(aucs.values()))) if aucs else float("nan")
    if "mel" in classes and classes.index("mel") in present:
        m = classes.index("mel")
        out["mel_sensitivity"] = float((pred[y == m] == m).mean())
        out["mel_specificity"] = float((pred[y != m] != m).mean()) if (y != m).any() else float("nan")
    conf = probs.max(1)
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    out["ece15"] = float(ece)
    return out


def concept_auroc(logits: np.ndarray, target: np.ndarray, weight: np.ndarray, names: list[str],
                  human_only: np.ndarray | None = None) -> dict:
    from sklearn.metrics import roc_auc_score

    out = {}
    for k, name in enumerate(names):
        sel = weight[:, k] > 0 if human_only is None else human_only[:, k]
        t = target[sel, k] >= 0.5
        if sel.sum() >= 10 and 0 < t.sum() < len(t):
            out[name] = float(roc_auc_score(t, logits[sel, k]))
    out["mean"] = float(np.mean(list(out.values()))) if out else float("nan")
    return out


# ----------------------------------------------------------------------------- EMA
class EMA:
    """Float32 exponential moving average of parameters; buffers are copied.

    The update count lives on the device, so ``update`` has no host sync and can be captured in a CUDA graph.
    Decay warms up as min(decay, (1 + n) / (10 + n)) after n updates.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).float().eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.num_updates = torch.zeros((), device=next(model.parameters()).device)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int | None = None) -> None:
        """``step`` is accepted for backward compatibility; the device-side counter is used."""
        self.num_updates.add_(1)
        d = torch.clamp((1 + self.num_updates) / (10 + self.num_updates), max=self.decay)
        ema_p = list(self.shadow.parameters())
        src_p = [p.detach().float() for p in model.parameters()]
        torch._foreach_mul_(ema_p, d)  # tensor-scalar foreach ops: capturable (lerp_ with a tensor weight syncs)
        torch._foreach_add_(ema_p, torch._foreach_mul(src_p, 1 - d))
        for b_ema, b in zip(self.shadow.buffers(), model.buffers()):
            b_ema.copy_(b)


# ----------------------------------------------------------------------------- telemetry
def die_with_parent() -> None:
    """Child-process hook (Linux): deliver SIGTERM to the child when its parent dies. Without it a trainer killed by
    SIGKILL (for example the out-of-memory killer, 2026-12-26) leaves its nvidia-smi sampler running for ever."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1
    except OSError:
        pass  # not Linux: the sampler is still stopped by Telemetry.__exit__ on a normal exit


class Telemetry:
    """Samples nvidia-smi at 1 Hz into a CSV for the whole job (utilisation, memory, power, temp)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.proc = None

    def __enter__(self):
        try:
            self.handle = open(self.path, "a")
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits", "-lms", "1000"], stdout=self.handle, stderr=subprocess.DEVNULL,
                preexec_fn=die_with_parent)
        except FileNotFoundError:
            self.proc = None
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self.handle.close()


def telemetry_summary(path: Path, start: str | None = None) -> dict:
    if not path.exists():
        return {}
    util = []
    mem = []
    for row in csv.reader(path.open()):
        if len(row) < 3:
            continue
        try:
            util.append(float(row[1]))
            mem.append(float(row[2]))
        except ValueError:
            continue
    if not util:
        return {}
    u = np.array(util)
    return {"samples": len(u), "util_mean": float(u.mean()), "util_median": float(np.median(u)),
            "util_ge90_frac": float((u >= 90).mean()), "mem_peak_mib": float(max(mem))}


# ----------------------------------------------------------------------------- ledger
def ledger_append(job: str, phase: str, seconds: float, status: str) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["timestamp", "phase", "job", "gpu_hours", "status"])
        writer.writerow([datetime.now().astimezone().isoformat(timespec="seconds"), phase, job,
                         f"{seconds / 3600:.4f}", status])


def ledger_total() -> float:
    if not LEDGER.exists():
        return 0.0
    with LEDGER.open() as handle:
        return sum(float(r["gpu_hours"]) for r in csv.DictReader(handle))


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def seconds(self) -> float:
        return time.perf_counter() - self.t0


def env_info() -> dict:
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": os.sys.version.split()[0]}
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    try:
        info["git_commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        info["git_dirty"] = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
    except Exception:
        pass
    return info
