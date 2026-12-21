"""Resumable parallel HTTP download with many ranged connections (stdlib only).

    python scripts/fetch_parallel.py <url> <output> [--connections 64] [--chunk-mb 8]

Some hosts (the ISIC and Dataverse S3 buckets from this network) throttle each connection to ~12 KB/s,
so one stream would take days for ISIC 2019; N ranged connections scale almost linearly. Completed chunks
are recorded in <output>.parts, so an interrupted download resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request

UA = {"User-Agent": "fetch-parallel/1.0"}  # generic client name; some hosts reject Python-urllib


def head(url: str) -> tuple[str, int]:
    """Follow redirects; return (final URL, size). Signed redirect URLs are re-resolved on expiry."""
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers["Content-Range"].split("/")[-1])
        return r.geturl(), total


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("output")
    p.add_argument("--connections", type=int, default=64)
    p.add_argument("--chunk-mb", type=float, default=8)
    a = p.parse_args()
    final_url, total = head(a.url)
    # small files: shrink chunks so every connection gets work (each connection is throttled separately)
    chunk = max(256 * 1024, min(int(a.chunk_mb * 2**20), total // (2 * a.connections) + 1))
    n_chunks = (total + chunk - 1) // chunk
    state_path = a.output + ".parts"
    done: set[int] = set()
    if os.path.exists(state_path) and os.path.exists(a.output) and os.path.getsize(a.output) == total:
        done = set(json.load(open(state_path))["done"])
    else:
        with open(a.output, "wb") as f:
            f.truncate(total)
    todo: queue.Queue = queue.Queue()
    for i in range(n_chunks):
        if i not in done:
            todo.put(i)
    lock = threading.Lock()
    fd = os.open(a.output, os.O_WRONLY)
    url_box = [final_url]
    got = [0]
    t0 = time.time()
    errors: list[str] = []

    def save_state() -> None:
        tmp = state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"url": a.url, "total": total, "chunk": chunk, "done": sorted(done)}, f)
        os.replace(tmp, state_path)

    def worker() -> None:
        while True:
            try:
                i = todo.get_nowait()
            except queue.Empty:
                return
            lo, hi = i * chunk, min(total, (i + 1) * chunk) - 1
            for attempt in range(30):
                try:
                    req = urllib.request.Request(url_box[0], headers={**UA, "Range": f"bytes={lo}-{hi}"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        if r.status != 206:
                            raise IOError(f"status {r.status}")
                        off = lo
                        while True:
                            buf = r.read(1 << 16)
                            if not buf:
                                break
                            os.pwrite(fd, buf, off)
                            off += len(buf)
                            with lock:
                                got[0] += len(buf)
                    if off != hi + 1:
                        raise IOError(f"short chunk {i}: {off - lo} of {hi - lo + 1} bytes")
                    with lock:
                        done.add(i)
                        save_state()
                    break
                except Exception as exc:  # noqa: BLE001 - retry anything transient
                    if "403" in str(exc) or "expired" in str(exc).lower():
                        try:
                            url_box[0] = head(a.url)[0]  # presigned redirect expired: resolve again
                        except Exception:  # noqa: BLE001
                            pass
                    time.sleep(min(60, 2 ** min(attempt, 6)))
            else:
                errors.append(f"chunk {i} failed after retries")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(a.connections, todo.qsize()))]
    for t in threads:
        t.start()
    already = len(done) * chunk
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        el = time.time() - t0
        rate = got[0] / max(el, 1e-6)
        left = total - min(total, already + got[0])
        print(f"[{time.strftime('%H:%M:%S')}] {os.path.basename(a.output)}: {len(done)}/{n_chunks} chunks, "
              f"{rate / 2**20:.2f} MiB/s, ETA {left / max(rate, 1) / 3600:.2f} h", flush=True)
    os.close(fd)
    if errors or len(done) != n_chunks:
        print(f"Incomplete: {errors[:3]} ({len(done)}/{n_chunks}); re-run to resume.", file=sys.stderr)
        return 1
    os.remove(state_path)
    print(f"Complete: {a.output} ({total / 2**30:.2f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
