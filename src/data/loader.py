"""Background-thread loader: memmap uint8 batches -> pinned host memory -> CUDA.

Reads are sorted by cache index for locality, then restored to the requested order.
At ~150 img/s and 196 KiB per 256-px image the loader needs ~30 MB/s, far below NVMe speed,
and its host footprint is ``prefetch`` batches regardless of dataset size.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    images: torch.Tensor          # (B, 3, S, S) uint8 on device
    masks: torch.Tensor           # (B, S, S) uint8 bit field on device
    y: torch.Tensor               # (B,) long, -1 = no class label (concept-only rows)
    concepts: torch.Tensor        # (B, K) float targets
    concept_w: torch.Tensor       # (B, K) float weights
    rows: np.ndarray              # (B,) protocol row positions


class MemmapLoader:
    def __init__(self, images: np.memmap, masks: np.memmap, cache_idx: np.ndarray, y: np.ndarray,
                 concepts: np.ndarray, concept_w: np.ndarray, device: torch.device, prefetch: int = 6) -> None:
        self.images, self.masks = images, masks
        self.cache_idx = cache_idx.astype(np.int64)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.concepts = torch.as_tensor(concepts)
        self.concept_w = torch.as_tensor(concept_w)
        self.device = device
        self.prefetch = prefetch

    def _read(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        ci = self.cache_idx[rows]
        order = np.argsort(ci, kind="stable")
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        img = np.ascontiguousarray(self.images[ci[order]][inverse])
        msk = np.ascontiguousarray(self.masks[ci[order]][inverse])
        return torch.from_numpy(img).pin_memory(), torch.from_numpy(msk).pin_memory()

    def iterate(self, rows: np.ndarray, batch_size: int, drop_last: bool = False):
        chunks = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
        if drop_last and chunks and len(chunks[-1]) < batch_size:
            chunks = chunks[:-1]
        q: queue.Queue = queue.Queue(self.prefetch)
        stop = threading.Event()

        def worker() -> None:
            try:
                for chunk in chunks:
                    if stop.is_set():
                        return
                    q.put((chunk, *self._read(chunk)))
            except Exception as exc:  # surfaced in the consumer thread
                q.put(exc)
            q.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                chunk, img, msk = item
                t = torch.as_tensor(chunk)
                yield Batch(
                    images=img.to(self.device, non_blocking=True).permute(0, 3, 1, 2),
                    masks=msk.to(self.device, non_blocking=True),
                    y=self.y[t].to(self.device, non_blocking=True),
                    concepts=self.concepts[t].to(self.device, non_blocking=True),
                    concept_w=self.concept_w[t].to(self.device, non_blocking=True),
                    rows=chunk,
                )
        finally:
            stop.set()
            while thread.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.05)
