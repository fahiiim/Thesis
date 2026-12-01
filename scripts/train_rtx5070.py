"""Fine-tune the existing Swin V2-B in BF16 on a single NVIDIA CUDA device."""

import argparse
import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from src.models.swin_classifier import EnhancedSwinTransformer
from src.utils.data_v2 import CLASSES, MEAN, STD
from src.utils.training_data import make_manifest


DEVICE = torch.device("cuda:0")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--duplicate-pairs", type=Path, help="CSV with image_id_a and image_id_b columns")
    parser.add_argument("--allow-subset", action="store_true", help="Permit an exploratory run on fewer than 10,015 images")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--objective", choices=["weighted-ce", "balanced-softmax"], default="weighted-ce")
    parser.add_argument("--batch-size", type=int, help="Omit to profile batch sizes automatically")
    parser.add_argument("--cuda-graph", action="store_true", help="Replay full training batches as a CUDA graph")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.epochs < 1 or (args.batch_size is not None and args.batch_size < 2):
        parser.error("Use at least one epoch and a batch size of at least two.")
    if args.cuda_graph and args.batch_size is None:
        parser.error("Pass a measured --batch-size with --cuda-graph.")
    return args


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


class ImageBatches:
    """Resident uint8 pixels and batched CUDA transforms avoid per-step host decoding."""

    def __init__(self, pixels, manifest):
        self.pixels = pixels.to(DEVICE, memory_format=torch.channels_last)
        self.targets = torch.as_tensor(manifest.dx.map(CLASSES.index).to_numpy(copy=True), device=DEVICE)
        self.indices = {
            name: torch.as_tensor(np.flatnonzero(manifest.split == name), device=DEVICE)
            for name in ("train", "validation", "test")
        }
        self.mean = torch.tensor(MEAN, device=DEVICE).reshape(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=DEVICE).reshape(1, 3, 1, 1)

    def read(self, indices, train=False):
        x = self.pixels.index_select(0, indices).float().mul_(1 / 255)
        if train:
            rand = torch.rand((8, len(x)), device=DEVICE)
            angle = (rand[0] - 0.5) * (30 * np.pi / 180)
            zoom = 0.9 + 0.10 * rand[1]
            flip_x = torch.where(rand[2] < 0.5, -1.0, 1.0)
            flip_y = torch.where(rand[3] < 0.3, -1.0, 1.0)
            cos, sin = angle.cos() * zoom, angle.sin() * zoom
            mat = torch.stack((cos * flip_x, -sin, 0.10 * (rand[4] - 0.5),
                               sin, cos * flip_y, 0.10 * (rand[5] - 0.5)), dim=1).reshape(-1, 2, 3)
            # Rotation, reflection and scale use one interpolation pass.
            # Flip columns of the rotation matrix to preserve the angle for every flip combination.
            mat[:, 0, 1] *= flip_y
            mat[:, 1, 0] *= flip_x
            grid = F.affine_grid(mat, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
            brightness = (0.9 + 0.2 * rand[6]).reshape(-1, 1, 1, 1)
            contrast = (0.9 + 0.2 * rand[7]).reshape(-1, 1, 1, 1)
            x = ((x - 0.5) * contrast + 0.5).mul_(brightness).clamp_(0, 1)
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last), self.targets[indices]


def make_optimizer(model, capturable=False):
    groups = [
        {"params": model.backbone.parameters(), "lr": 3e-5},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ]
    if capturable:
        for group in groups:
            group["lr"] = torch.tensor(group["lr"], device=DEVICE)
    return torch.optim.AdamW(groups, weight_decay=0.01, fused=True, capturable=capturable)


def train_step(model, optimizer, batches, indices, weights, log_prior=None):
    x, targets = batches.read(indices, train=True)
    optimizer.zero_grad(set_to_none=True)
    # The existing classifier contains BatchNorm and a final train batch can have one image.
    bn = model.classifier[3]
    bn.train(len(indices) > 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
        if log_prior is not None:
            logits = logits.float() + log_prior
        loss = F.cross_entropy(logits, targets, weight=weights)
    loss.backward()
    optimizer.step()
    return loss.detach()


def train_epoch(model, optimizer, batches, shuffled, batch_size, weights, use_graph, log_prior=None):
    loss_sum = torch.zeros((), device=DEVICE)
    chunks = shuffled.split(batch_size)
    if use_graph and len(shuffled) // batch_size > 3:
        # Warm up on real batches and capture one fixed-shape training step.
        # The graph is released before a partial last batch or evaluation.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for indices in chunks[:3]:
                loss_sum += train_step(model, optimizer, batches, indices, weights, log_prior) * batch_size
        torch.cuda.current_stream().wait_stream(stream)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(DEVICE)
        torch.cuda.empty_cache()
        fixed_ids = torch.empty_like(chunks[0])
        fixed_ids.copy_(chunks[3])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_loss = train_step(model, optimizer, batches, fixed_ids, weights, log_prior)
        full = len(shuffled) // batch_size
        for indices in chunks[3:full]:
            fixed_ids.copy_(indices)
            graph.replay()
            loss_sum += graph_loss * batch_size
        torch.cuda.synchronize(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        del graph_loss, graph
        torch.cuda.empty_cache()
        chunks = chunks[full:]

    for indices in chunks:
        loss_sum += train_step(model, optimizer, batches, indices, weights, log_prior) * len(indices)
    return (loss_sum / len(shuffled)).item()


def profile_batches(batches, weights, log_prior=None):
    results = []
    for size in (8, 16, 24, 32, 40):
        model = optimizer = None
        try:
            torch.cuda.reset_peak_memory_stats(DEVICE)
            model = EnhancedSwinTransformer().to(DEVICE, memory_format=torch.channels_last)
            optimizer = make_optimizer(model)
            ids = batches.indices["train"][:size]
            for _ in range(3):
                train_step(model, optimizer, batches, ids, weights, log_prior)
            torch.cuda.synchronize(DEVICE)
            start = perf_counter()
            for _ in range(12):
                train_step(model, optimizer, batches, ids, weights, log_prior)
            torch.cuda.synchronize(DEVICE)
            result = {"batch_size": size, "images_per_second": len(ids) * 12 / (perf_counter() - start),
                      "peak_allocated_mib": torch.cuda.max_memory_allocated(DEVICE) / 2**20,
                      "peak_reserved_mib": torch.cuda.max_memory_reserved(DEVICE) / 2**20}
        except torch.cuda.OutOfMemoryError:
            result = {"batch_size": size, "out_of_memory": True}
        finally:
            del optimizer, model
            gc.collect()
            torch.cuda.empty_cache()
        results.append(result)
        print(f"Batch profiling: {result}", flush=True)
        if result.get("out_of_memory"):
            break
    usable = [result for result in results if "images_per_second" in result]
    if not usable:
        raise RuntimeError("Auto-tuning could not fit batch 8. Retry with --batch-size 4.")
    fastest = max(result["images_per_second"] for result in usable)
    selected = next(result["batch_size"] for result in usable if result["images_per_second"] >= 0.97 * fastest)
    return selected, results


@torch.inference_mode()
def evaluate(model, batches, split, batch_size):
    model.eval()
    indices = batches.indices[split]
    logits = []
    for chunk in indices.split(batch_size):
        x, _ = batches.read(chunk)
        logits.append(model(x).float())
    logits = torch.cat(logits)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError(f"Non-finite {split} logits.")
    probs = logits.softmax(1).cpu().numpy()
    labels = batches.targets[indices].cpu().numpy()
    preds = probs.argmax(axis=1)
    metrics = {
        "images": len(labels), "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "macro_auroc_ovr": float(roc_auc_score(labels, probs, average="macro", multi_class="ovr")),
        "per_class_recall": {name: float((preds[labels == i] == i).mean()) for i, name in enumerate(CLASSES)},
    }
    return metrics, logits.cpu().numpy()


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA-capable PyTorch build with native BF16 support is required.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    available, total = torch.cuda.mem_get_info(DEVICE)
    if available <= 3 * 2**30:
        raise RuntimeError("At least 3 GiB of free CUDA memory is required to begin training.")
    # Leave headroom for the Windows desktop and avoid WDDM shared-memory spill.
    torch.cuda.set_per_process_memory_fraction((available - 768 * 2**20) / total, DEVICE)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    manifest, pixels = make_manifest(args.metadata, args.images, args.split_seed, args.duplicate_pairs)
    exploratory = len(manifest) != 10015
    if exploratory and not args.allow_subset:
        raise ValueError("Expected all 10,015 HAM10000 images. Use --allow-subset for an exploratory run.")
    manifest.to_csv(args.run_dir / "split_manifest.csv", index=False)
    counts = manifest.groupby(["split", "dx"]).size().unstack(fill_value=0)
    print(f"{torch.cuda.get_device_name(DEVICE)} | CUDA {torch.version.cuda} | BF16 | {len(manifest)} images", flush=True)
    print(counts.to_string(), flush=True)
    batches = ImageBatches(pixels, manifest)
    del pixels
    train_idx = batches.indices["train"]
    counts_train = torch.bincount(batches.targets[train_idx], minlength=len(CLASSES)).float()
    weights, log_prior = None, None
    if args.objective == "balanced-softmax":
        # Conditioning on the empirical train prior in the loss lets raw logits
        # represent a class-balanced decision rule at inference.
        log_prior = (counts_train / counts_train.sum()).log()
    else:
        weights = counts_train.rsqrt()
        weights /= weights.mean()
    if args.batch_size is None:
        batch_size, profile = profile_batches(batches, weights, log_prior)
    else:
        batch_size, profile = args.batch_size, []
    write_json(args.run_dir / "run_config.json", {
        "metadata": str(args.metadata), "metadata_sha256": hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256((args.run_dir / "split_manifest.csv").read_bytes()).hexdigest(),
        "images": str(args.images), "image_count": len(manifest), "subset": exploratory,
        "split_seed": args.split_seed, "seed": args.seed, "epochs": args.epochs, "batch_size": batch_size,
        "device": torch.cuda.get_device_name(DEVICE), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cuda_graph": args.cuda_graph,
        "init": "torchvision Swin_V2_B_Weights.IMAGENET1K_V1", "classes": CLASSES,
        "duplicate_pairs": str(args.duplicate_pairs) if args.duplicate_pairs else None, "batch_profile": profile,
        "precision": "BF16 AMP training; float32 evaluation with TF32 matmuls where available",
        "optimizer": "fused AdamW", "backbone_lr": 3e-5, "classifier_lr": 3e-4, "weight_decay": 0.01,
        "selection_metric": "validation balanced accuracy", "objective": args.objective,
        "class_weights": weights.cpu().tolist() if weights is not None else None,
        "training_class_counts": counts_train.int().cpu().tolist(),
    })

    # Auto-tuning consumes random numbers and updates a throwaway model. Reset before fitting.
    torch.manual_seed(args.seed)
    model = EnhancedSwinTransformer(pretrained=True).to(DEVICE, memory_format=torch.channels_last)
    optimizer = make_optimizer(model, capturable=args.cuda_graph)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score = -1.0
    history = []
    best_path = args.run_dir / "best.pth"
    print(f"Training using batch size {batch_size} for {args.epochs} epochs.", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.cuda_graph:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize(DEVICE)
        train_started = datetime.now().astimezone().isoformat()
        start = perf_counter()
        shuffled = train_idx[torch.randperm(len(train_idx), device=DEVICE)]
        loss = train_epoch(model, optimizer, batches, shuffled, batch_size, weights, args.cuda_graph, log_prior)
        seconds = perf_counter() - start
        train_finished = datetime.now().astimezone().isoformat()
        if not np.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
        validation, _ = evaluate(model, batches, "validation", batch_size)
        row = {"epoch": epoch, "train_loss": loss, "train_seconds": seconds,
               "train_started": train_started, "train_finished": train_finished,
               "train_images_per_second": len(train_idx) / seconds,
               "peak_allocated_mib": torch.cuda.max_memory_allocated(DEVICE) / 2**20,
               "peak_reserved_mib": torch.cuda.max_memory_reserved(DEVICE) / 2**20,
               "validation": validation}
        history.append(row)
        if validation["balanced_accuracy"] > best_score:
            best_score = validation["balanced_accuracy"]
            checkpoint(best_path, {"model_state_dict": model.state_dict(), "epoch": epoch,
                                   "label_map": {name: i for i, name in enumerate(CLASSES)},
                                   "validation": validation})
        scheduler.step()
        write_json(args.run_dir / "history.json", history)
        print(f"Epoch {epoch:02d} | loss {loss:.4f} | val balanced acc {best_score:.4f} best, "
              f"{validation['balanced_accuracy']:.4f} current | {len(train_idx) / seconds:.1f} img/s | "
              f"reserved {row['peak_reserved_mib']:.0f} MiB", flush=True)

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_metrics, logits = evaluate(model, batches, "test", batch_size)
    test_predictions = manifest.loc[manifest.split == "test", ["image_id", "lesion_id", "group_id", "dx"]].copy()
    for index, name in enumerate(CLASSES):
        test_predictions[f"logit_{name}"] = logits[:, index]
    test_predictions.to_csv(args.run_dir / "test_predictions.csv", index=False)
    write_json(args.run_dir / "test_metrics.json", {"selected_epoch": best["epoch"], **test_metrics})
    print(f"Test metrics: {test_metrics}", flush=True)


if __name__ == "__main__":
    main()
