"""Performance profiles, hardware-aware recommendations and the built-in quick benchmark (lead-owned).

Profiles only set resource limits and accuracy/speed preferences; they never change safety behaviour,
duplicate-verification rules or checksum verification.
"""
from __future__ import annotations

import json
import os
import time

import psutil

from .db.database import utcnow

PROFILES = ("low_resource", "balanced", "max_performance", "max_accuracy")
PROFILE_LABELS = {"low_resource": "Low resource", "balanced": "Balanced", "max_performance": "Maximum performance",
                  "max_accuracy": "Maximum accuracy"}
BENCHMARK_KEY = "benchmark_last"


def hardware() -> dict:
    vm = psutil.virtual_memory()
    out = {"cpu_threads": psutil.cpu_count() or 1, "cpu_cores": psutil.cpu_count(logical=False) or 1,
           "ram_gb": round(vm.total / 2**30, 1), "gpu": None, "vram_gb": None, "cuda": False}
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        out["gpu"] = name.decode() if isinstance(name, bytes) else name
        out["vram_gb"] = round(pynvml.nvmlDeviceGetMemoryInfo(handle).total / 2**30, 1)
    except Exception:
        pass
    try:
        import torch
        out["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    return out


def profile_settings(profile: str, hw: dict | None = None) -> dict:
    """Concrete limits/prefs for a profile on this machine ({"limits": {...}, "prefs": {...}})."""
    hw = hw or hardware()
    threads, ram, vram = hw["cpu_threads"], hw["ram_gb"], hw["vram_gb"] or 0
    gpu = bool(hw["cuda"] and vram >= 3)
    free_threads = max(1, threads - 2)
    if profile == "low_resource":
        limits = dict(cpu_workers=2, scan_cpu_slots=2, ssd_scan_workers=2, hdd_scan_workers=1,
                      ai_batch_size=8, ai_max_batch_size=16, gpu_memory_budget_gb=min(2.5, vram * 0.35) if gpu else 0.0,
                      ram_budget_gb=max(2.0, min(3.0, ram * 0.2)), use_fp16=True, allow_gpu=gpu)
        prefs = dict(face_detection_max_side=640, caption_beams=1)
    elif profile == "max_performance":
        limits = dict(cpu_workers=min(16, free_threads), scan_cpu_slots=0, ssd_scan_workers=8, hdd_scan_workers=1,
                      ai_batch_size=64, ai_max_batch_size=128, gpu_memory_budget_gb=round(vram * 0.8, 1) if gpu else 0.0,
                      ram_budget_gb=round(max(4.0, ram * 0.6), 1), use_fp16=True, allow_gpu=gpu)
        prefs = dict(face_detection_max_side=1024, caption_beams=1)
    else:   # balanced and max_accuracy share resource limits
        limits = dict(cpu_workers=min(8, free_threads), scan_cpu_slots=0, ssd_scan_workers=4, hdd_scan_workers=1,
                      ai_batch_size=32, ai_max_batch_size=64, gpu_memory_budget_gb=round(min(5.0, vram * 0.65), 1) if gpu else 0.0,
                      ram_budget_gb=round(max(3.0, min(6.0, ram * 0.4)), 1), use_fp16=True, allow_gpu=gpu)
        prefs = dict(face_detection_max_side=1280 if profile == "max_accuracy" else 1024, caption_beams=3)
    if not gpu:
        limits["gpu_memory_budget_gb"] = 1.0   # unused on CPU, kept positive for validation
    return {"limits": limits, "prefs": prefs}


def recommend(hw: dict | None = None, bench: dict | None = None) -> dict:
    hw = hw or hardware()
    reasons = []
    if hw["ram_gb"] < 8 or hw["cpu_threads"] <= 4:
        profile = "low_resource"
        reasons.append(f"{hw['ram_gb']} GB RAM / {hw['cpu_threads']} CPU threads")
    elif hw["ram_gb"] >= 32 and hw["cpu_threads"] >= 16 and (hw["vram_gb"] or 0) >= 8:
        profile = "max_performance"
        reasons.append("32 GB+ RAM, 16+ threads and 8 GB+ VRAM")
    else:
        profile = "balanced"
        reasons.append(f"{hw['ram_gb']} GB RAM, {hw['cpu_threads']} threads, {hw['vram_gb'] or 0} GB VRAM")
    settings = profile_settings(profile, hw)
    if bench and bench.get("scan_scaling"):
        # Use the measured scaling knee: the smallest slot count reaching 90 % of the best throughput.
        best = max(r["images_per_s"] for r in bench["scan_scaling"])
        knee = min(r["slots"] for r in bench["scan_scaling"] if r["images_per_s"] >= 0.9 * best)
        settings["limits"]["scan_cpu_slots"] = knee
        reasons.append(f"CPU analysis scales to about {knee} parallel images on this machine")
    if bench and bench.get("gpu_batch"):
        cap = settings["limits"]["ai_max_batch_size"]
        allowed = [r for r in bench["gpu_batch"] if r["batch"] <= cap] or bench["gpu_batch"][:1]
        best = max(allowed, key=lambda r: r["images_per_s"])
        settings["limits"]["ai_batch_size"] = min(best["batch"], cap)
        reasons.append(f"GPU embedding is fastest at batch {best['batch']} within this profile")
    if not hw["cuda"]:
        reasons.append("no CUDA GPU: AI runs on the CPU (slower)")
    return {"profile": profile, "label": PROFILE_LABELS[profile], "settings": settings, "reasons": reasons}


def _bench_work(data: bytes) -> None:
    """Decode + analyse one synthetic image (top-level so the scan's process pool can run it)."""
    from .media import analysis
    from .media.decode import decode_image
    analysis.analyze(decode_image(data, "jpg"))


def quick_benchmark(ctx, conn) -> dict:
    """~30-60 s: CPU image-analysis scaling on synthetic in-memory images and GPU embedding throughput.
    Reads and writes no user files."""
    import io
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(1)
    samples = []
    for i in range(12):
        w, h = (4032, 3024) if i % 3 == 0 else (1920, 1080)
        base = rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8)
        img = Image.fromarray(base).resize((w, h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        samples.append(buf.getvalue())

    result = {"at": utcnow(), "hardware": hardware(), "scan_scaling": [], "gpu_batch": []}
    threads = result["hardware"]["cpu_threads"]
    levels = sorted({1, 2, 4, 8, min(12, threads), min(16, threads)})
    ctx.progress(0, len(levels) + 3, stage="cpu")
    for k, slots in enumerate(levels):
        ctx.check()
        # Same mechanism as scanning: one worker process per parallel image (start-up excluded).
        with ProcessPoolExecutor(slots) as pool:
            list(pool.map(_bench_work, samples[:slots]))
            work = samples * max(2, slots // 2)          # several images per worker at every level
            started = time.perf_counter()
            list(pool.map(_bench_work, work))
            rate = len(work) / (time.perf_counter() - started)
        result["scan_scaling"].append({"slots": slots, "images_per_s": round(rate, 2)})
        ctx.progress(k + 1, stage="cpu")
    if result["hardware"]["cuda"]:
        from .ai import service
        from .ai.models import manager
        try:
            manager().pick_device()
            images = [Image.fromarray(rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)) for _ in range(128)]
            service.embed_images(images[:8])           # load + warm up
            from .config import get_settings
            limits = get_settings().limits
            saved_batch, saved_max = manager().batch_size, limits.ai_max_batch_size
            try:
                for batch in (16, 32, 64):
                    ctx.check()
                    # Fixed batch: adaptive growth is pinned so the label matches what was measured.
                    manager().batch_size, limits.ai_max_batch_size = batch, batch
                    started = time.perf_counter()
                    service.embed_images(images)
                    result["gpu_batch"].append({"batch": batch,
                                                "images_per_s": round(len(images) / (time.perf_counter() - started), 1)})
            finally:
                manager().batch_size, limits.ai_max_batch_size = saved_batch, saved_max
                ctx.progress(len(levels) + len(result["gpu_batch"]), stage="gpu")
        finally:
            manager().unload_all()
    result["recommendation"] = recommend(result["hardware"], result)
    conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                 (BENCHMARK_KEY, json.dumps(result)))
    return result


def last_benchmark(conn) -> dict | None:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (BENCHMARK_KEY,)).fetchone()
    return json.loads(row[0]) if row else None


def register_jobs():
    from contextlib import closing

    from .db.database import connect
    from .jobs.registry import register

    @register("benchmark")
    def run(ctx):
        with closing(connect(ctx.db_path)) as conn:
            quick_benchmark(ctx, conn)
