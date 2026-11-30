"""Visual signatures from orientation-normalized decoded pixels."""
from __future__ import annotations

import cv2
import numpy as np
import pdqhash
from PIL import Image

from ..quality.score import measure_quality
from .types import ContentAnalysis, DecodedImage


def _pack(bits: np.ndarray) -> bytes:
    return np.packbits(bits.reshape(-1)).tobytes()


def perceptual_hash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    bits[0] = False
    return int.from_bytes(_pack(bits), "big")


def analyze(decoded: DecodedImage) -> ContentAnalysis:
    image = decoded.image
    # Limit the analysis buffer before converting large images to RGB.
    if max(image.size) > 1024:
        scale = 1024 / max(image.size)
        image = image.resize(tuple(max(1, round(d * scale)) for d in image.size),
                             Image.Resampling.LANCZOS)
    if image.mode == "RGBA":
        matte = Image.new("RGBA", image.size, (127, 127, 127, 255))
        matte.alpha_composite(image)
        image = matte
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = int.from_bytes(_pack(small[:, 1:] > small[:, :-1]), "big")
    pdq, pdq_quality = pdqhash.compute(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    color_sig = cv2.resize(lab, (4, 4), interpolation=cv2.INTER_AREA).tobytes()
    return ContentAnalysis(perceptual_hash(gray), dhash, _pack(pdq), int(pdq_quality),
                           color_sig, measure_quality(gray, decoded))
