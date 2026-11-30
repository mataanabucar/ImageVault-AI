"""Synthetic, representative library for performance and accuracy benchmarks (never real photos).

Usage: python tools/make_perf_library.py OUT_DIR COUNT [--seed 7] [--workers N]

Mix (by item): ~74 % unique photos (12 MP / 6 MP / 2 MP / 1.2 MP JPEG, some PNG screenshots and WebP),
8 % exact copies, 6 % recompressed, 4 % resized, 3 % format-converted, 3 % meaningful edits (local
retouch: must never be treated as redundant), 2 % app/system images in folders the exclusion rules
skip. Writes OUT_DIR/truth.json with every item's kind and original.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZES = [((4032, 3024), 0.25), ((3000, 2000), 0.15), ((1920, 1080), 0.40), ((1280, 960), 0.20)]
KINDS = [("unique", 0.74), ("exact", 0.08), ("recompressed", 0.06), ("resized", 0.04),
         ("converted", 0.03), ("edited", 0.03), ("system", 0.02)]
CAMERAS = [("Canon", "Canon EOS 80D"), ("Apple", "iPhone 13"), ("SONY", "ILCE-7M3"), ("NIKON", "D750")]


def _pick(rng, table):
    r, acc = rng.random(), 0.0
    for value, weight in table:
        acc += weight
        if r < acc:
            return value
    return table[-1][0]


def render(seed: int, size) -> np.ndarray:
    """Photo-like procedural scene: gradient sky/ground, shapes, low-frequency texture, sensor grain."""
    rng = np.random.default_rng(seed)
    w, h = size
    top, bottom = rng.integers(0, 255, 3), rng.integers(0, 255, 3)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = (top * (1 - t) + bottom * t) * np.ones((1, w, 1), np.float32)
    canvas = img.astype(np.uint8)
    for _ in range(int(rng.integers(12, 40))):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        a, b = int(rng.integers(w // 60, w // 6)), int(rng.integers(h // 60, h // 6))
        if rng.random() < 0.5:
            cv2.ellipse(canvas, (cx, cy), (a, b), float(rng.integers(0, 180)), 0, 360, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (cx - a, cy - b), (cx + a, cy + b), color, -1, cv2.LINE_AA)
    texture = rng.normal(0, 18, (max(2, h // 24), max(2, w // 24), 3)).astype(np.float32)
    texture = cv2.resize(texture, (w, h), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 4.0, (h, w, 3)).astype(np.float32)
    out = canvas.astype(np.float32) + texture + grain
    return np.clip(out, 0, 255).astype(np.uint8)


def _exif(rng, index):
    make, model = CAMERAS[index % len(CAMERAS)]
    exif = Image.Exif()
    exif[271], exif[272] = make, model
    stamp = f"{2015 + index % 10}:{1 + index % 12:02d}:{1 + index % 28:02d} {index % 24:02d}:{index % 60:02d}:{(index * 7) % 60:02d}"
    exif[306] = stamp
    exif.get_ifd(0x8769)[36867] = stamp
    return exif


def make_unique(task):
    out, rel, seed, size, fmt, quality, camera = task
    pixels = render(seed, size)
    path = Path(out) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(pixels)
    if fmt == "png":
        image = image.quantize(64).convert("RGB")      # screenshot-like flat colours
        image.save(path, "PNG", optimize=False)
    elif fmt == "webp":
        image.save(path, "WEBP", quality=quality)
    else:
        kwargs = {"exif": _exif(random.Random(seed), seed)} if camera else {}
        image.save(path, "JPEG", quality=quality, **kwargs)
    return rel


def make_derived(task):
    out, rel, kind, source, seed = task
    src, dst = Path(out) / source, Path(out) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    if kind == "exact":
        shutil.copyfile(src, dst)
        return rel
    with Image.open(src) as im:
        image = im.convert("RGB")
        exif = im.getexif()
    if kind == "recompressed":
        image.save(dst, "JPEG", quality=rng.choice([55, 65, 75]))
    elif kind == "resized":
        scale = rng.choice([0.5, 0.4, 0.3])
        image.resize((max(64, int(image.width * scale)), max(64, int(image.height * scale))),
                     Image.Resampling.LANCZOS).save(dst, "JPEG", quality=85)
    elif kind == "converted":
        image.save(dst, "PNG" if dst.suffix == ".png" else "WEBP", **({} if dst.suffix == ".png" else {"quality": 90}))
    elif kind == "edited":
        arr = np.asarray(image).copy()
        h, w = arr.shape[:2]
        bw, bh = max(24, w // 9), max(24, h // 9)
        x, y = rng.randrange(0, w - bw), rng.randrange(0, h - bh)
        arr[y:y + bh, x:x + bw] = np.clip(arr[y:y + bh, x:x + bw].astype(int) + 70, 0, 255)
        cv2.putText(arr, "EDIT", (x, y + bh // 2), cv2.FONT_HERSHEY_SIMPLEX, max(1, w / 1200), (255, 255, 255), 3)
        Image.fromarray(arr).save(dst, "JPEG", quality=92, exif=exif)
    return rel


def plan(count, seed):
    rng = random.Random(seed)
    uniques, items = [], []
    for i in range(count):
        kind = "unique" if not uniques else _pick(rng, KINDS)
        if kind == "system":
            folder = rng.choice(["AppData/Local/Google/Chrome/User Data/Default/Cache",
                                 "Projects/site/node_modules/pkg/img", "Games/Steam/steamapps/common/x/textures"])
            items.append({"path": f"{folder}/asset_{i:06d}.png", "kind": kind, "seed": seed * 1_000_003 + i,
                          "size": (256, 256), "fmt": "png", "quality": 0, "camera": False})
            continue
        if kind == "unique":
            size = _pick(rng, SIZES)
            fmt = "png" if rng.random() < 0.05 else "webp" if rng.random() < 0.03 else "jpeg"
            album = f"Photos/{2015 + (i // 400) % 10}/Album {i // 120:03d}"
            name = {"png": f"Screenshot_{i:06d}.png", "webp": f"web_{i:06d}.webp"}.get(fmt, f"IMG_{i:06d}.jpg")
            folder = "Screenshots" if fmt == "png" else album
            item = {"path": f"{folder}/{name}", "kind": kind, "seed": seed * 1_000_003 + i, "size": size,
                    "fmt": fmt, "quality": rng.choice([82, 88, 92, 95]), "camera": fmt == "jpeg" and rng.random() < 0.6}
            uniques.append(item["path"])
            items.append(item)
            continue
        source = rng.choice([u for u in uniques[-400:] if u.endswith(".jpg")] or uniques[-1:])
        stem = Path(source).stem
        folder = {"exact": "Backup/Old PC/Pictures", "recompressed": "Downloads", "resized": "Phone/Shared",
                  "converted": "Exports", "edited": "Photos/Edited"}[kind]
        ext = ".jpg" if kind != "converted" else rng.choice([".png", ".webp"])
        items.append({"path": f"{folder}/{stem}_{kind}_{i:06d}{ext}", "kind": kind, "of": source,
                      "seed": seed * 1_000_003 + i})
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("count", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = plan(args.count, args.seed)
    base = [(str(out), it["path"], it["seed"], tuple(it["size"]), it["fmt"], it["quality"], it["camera"])
            for it in items if it["kind"] in ("unique", "system")]
    derived = [(str(out), it["path"], it["kind"], it["of"], it["seed"]) for it in items if "of" in it]
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(make_unique, base, chunksize=4):
            pass
        for _ in pool.imap_unordered(make_derived, derived, chunksize=4):
            pass
    truth = {"count": len(items), "seed": args.seed,
             "items": [{k: it[k] for k in ("path", "kind", "of") if k in it} for it in items]}
    (out / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{len(items)} files, {total / 1e9:.2f} GB in {out}")


if __name__ == "__main__":
    main()
