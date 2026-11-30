"""Generate a larger synthetic library for throughput benchmarks (never real photos).

Usage: python tools/make_bench_library.py OUT_DIR [COUNT=1500]
~10% exact copies, ~10% recompressed copies, the rest unique procedural photos (1600x1200 JPEG).
"""
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
rng = random.Random(7)
os.makedirs(out, exist_ok=True)
made = []
for i in range(n):
    sub = os.path.join(out, f"Camera Roll {i // 250:02d}")
    os.makedirs(sub, exist_ok=True)
    p = os.path.join(sub, f"IMG_{i:05d}.jpg")
    r = rng.random()
    if made and r < 0.10:
        shutil.copyfile(rng.choice(made), p)
        continue
    if made and r < 0.20:
        Image.open(rng.choice(made)).save(p, "JPEG", quality=rng.choice([60, 75, 85]))
        continue
    w, h = 1600, 1200
    base = np.zeros((h, w, 3), np.float32)
    c1, c2 = np.array([rng.randrange(256) for _ in range(3)]), np.array([rng.randrange(256) for _ in range(3)])
    t = np.linspace(0, 1, h)[:, None, None]
    base[:] = c1 * (1 - t) + c2 * t
    base += np.random.default_rng(i).normal(0, 6, base.shape)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(rng.randrange(8, 30)):
        x, y, s = rng.randrange(w), rng.randrange(h), rng.randrange(20, 300)
        col = tuple(rng.randrange(256) for _ in range(3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)((x, y, x + s, y + s * rng.uniform(0.5, 1.5)), fill=col)
    im.filter(ImageFilter.GaussianBlur(0.6)).save(p, "JPEG", quality=92)
    made.append(p)
print(f"{n} files in {out}")
