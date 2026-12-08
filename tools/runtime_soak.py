"""Sustained llama.cpp teacher load test (v0.5.0 hybrid runtime check).

  python tools/runtime_soak.py --lib <library dir> --out <dir> --minutes 6 [--images 64]

Runs the staged method continuously on app-owned thumbnails of non-protected images (read-only database) with as
many workers as the running server has slots, sampling the llama-server process and the system every 2 s.
Reports throughput, latency, failures, and memory growth (linear slope of the server's private bytes over the
last two thirds of the run) so prompt-cache style growth is visible. Start the server first with
tools/start_teacher_server.ps1 -Parallel N.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.learning import data as LD  # noqa: E402
from imagevault.learning import hybrid as HY  # noqa: E402
from imagevault.learning import methods as M  # noqa: E402
from imagevault.learning import teacher as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--images", type=int, default=64)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect((a.lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)
    ids, emb = LD.embeddings(conn)
    prot = LD.protected_ids(conn, ids, emb)
    pool = [c for c in ids if c not in prot]
    pick = [pool[i] for i in LD.kcenter(emb[[ids.index(c) for c in pool]], a.images)]
    paths = LD.thumb_paths(conn, a.lib, pick)
    imgs = [T.thumb_jpeg(Path(paths[c])) for c in pick if c in paths]
    be = T.LlamaCppBackend(timeout=300)
    info = HY.server_info(be)
    slots = info["slots"]
    res = HY.Resources({"ram_mb": 1e9, "vram_mb": 1e9, "min_free_ram_mb": 0})
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append(res.sample())
            time.sleep(2)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    lat, fails, n = [], 0, 0
    lock = threading.Lock()
    end = time.time() + 60 * a.minutes
    t0 = time.time()

    def one(img):
        nonlocal fails, n
        if time.time() > end:
            return
        s = time.perf_counter()
        try:
            lab, _ = M.staged(be, img)
            ok = lab is not None
        except Exception:  # noqa: BLE001
            ok = False
        with lock:
            lat.append(time.perf_counter() - s)
            n += 1
            fails += 0 if ok else 1
    with ThreadPoolExecutor(slots) as ex:
        while time.time() < end:
            list(ex.map(one, imgs))
    wall = time.time() - t0
    stop.set()
    th.join()
    pv = [(s["t"], s.get("llama_private_mb")) for s in samples if s.get("llama_private_mb")]
    tail = pv[len(pv) // 3:]
    slope = float(np.polyfit([t for t, _ in tail], [v for _, v in tail], 1)[0] * 60) if len(tail) > 3 else None
    out = {"slots": slots, "runtime": info["runtime"], "minutes": round(wall / 60, 2), "requests": n, "failures": fails,
           "images_per_minute": round(60 * n / wall, 1), "latency_p50_s": round(float(np.median(lat)), 2),
           "latency_p95_s": round(float(np.percentile(lat, 95)), 2),
           "llama_private_mb": {"start": pv[0][1] if pv else None, "end": pv[-1][1] if pv else None,
                                "peak": res.peak["llama_private_mb"], "slope_mb_per_min": round(slope, 1)
                                if slope is not None else None},
           "llama_ws_peak_mb": res.peak["llama_ws_mb"], "gpu_used_peak_mb": res.peak["gpu_used_mb"],
           "min_available_ram_mb": res.peak["min_available_mb"]}
    (a.out / f"soak-{slots}slot.json").write_text(json.dumps({**out, "samples": samples}, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
