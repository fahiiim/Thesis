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
    has_attr: torch.Tensor        # (B,) bool: ISIC 2018 attribute masks present


class MemmapLoader:
    def __init__(self, images: np.memmap, masks: np.memmap, cache_idx: np.ndarray, y: np.ndarray,
                 concepts: np.ndarray, concept_w: np.ndarray, device: torch.device, prefetch: int = 6,
                 has_attr: np.ndarray | None = None) -> None:
        self.images, self.masks = images, masks
        self.cache_idx = cache_idx.astype(np.int64)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.concepts = torch.as_tensor(concepts, dtype=torch.float32)
        self.concept_w = torch.as_tensor(concept_w, dtype=torch.float32)
        self.has_attr = torch.as_tensor(np.zeros(len(y), bool) if has_attr is None else np.asarray(has_attr, bool))
        self.device = device
        self.prefetch = prefetch

    def _read(self, rows: np.ndarray) -> tuple:
        """Everything a batch needs, gathered and pinned in the worker thread, so the consumer only issues
        asynchronous copies (a non_blocking copy from pageable memory would stall the CUDA stream)."""
        ci = self.cache_idx[rows]
        order = np.argsort(ci, kind="stable")
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        img = np.ascontiguousarray(self.images[ci[order]][inverse])
        msk = np.ascontiguousarray(self.masks[ci[order]][inverse])
        t = torch.as_tensor(rows)
        return tuple(a.pin_memory() for a in (torch.from_numpy(img), torch.from_numpy(msk), self.y[t],
                                                  self.concepts[t], self.concept_w[t], self.has_attr[t]))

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
                chunk, img, msk, y, con, cw, ha = item
                dev = lambda a: a.to(self.device, non_blocking=True)  # noqa: E731
                yield Batch(images=dev(img).permute(0, 3, 1, 2), masks=dev(msk), y=dev(y), concepts=dev(con),
                            concept_w=dev(cw), rows=chunk, has_attr=dev(ha))
        finally:
            stop.set()
            while thread.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.05)
