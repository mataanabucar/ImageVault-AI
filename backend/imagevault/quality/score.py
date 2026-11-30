"""Local, heuristic measurements on luminance normalized to at most 1024 pixels."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..media.types import DecodedImage, QualityMetrics

# IJG's reference luminance matrix, in the natural order returned by Pillow.
_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
])
_QUALITIES = np.arange(1, 101)
_SCALES = np.where(_QUALITIES < 50, 5000 // _QUALITIES, 200 - 2 * _QUALITIES)
_TABLES = np.clip((_SCALES[:, None] * _LUMA + 50) // 100, 1, 255)


def estimate_jpeg_quality(tables: list[list[int]] | None) -> int | None:
    if not tables or len(tables[0]) != 64:
        return None
    error = np.mean(np.abs(np.log(_TABLES) - np.log(np.maximum(1, tables[0]))), axis=1)
    return int(np.argmin(error) + 1)


def _detail(gray: np.ndarray, laplacian: np.ndarray, noise: float) -> tuple[float, float, dict]:
    if min(gray.shape) < 64 or float(gray.std()) < 5:
        return 0.0, 1.0, {}
    # Reject flat graphics and uniform gradients as evidence of interpolated detail.
    edge_density = float(np.mean(np.abs(laplacian) > 5))
    if edge_density < 0.008:
        return 0.0, 1.0, {"edge_density": edge_density}
    h, w = gray.shape
    candidates = []
    for step in (2, 3, 4):
        low = cv2.resize(gray, (w // step, h // step), interpolation=cv2.INTER_AREA)
        reconstructed = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        rmse = float(np.sqrt(np.mean((gray - reconstructed) ** 2)))
        candidates.append((step, rmse))
    # Normalize against structural detail so low-contrast natural images are less
    # likely to be interpreted as artificial enlargements.
    structural = float(np.std(gray - cv2.GaussianBlur(gray, (0, 0), 2)))
    high_band = float(np.std(laplacian)) / max(structural, 1.0)
    score = 0.0
    factor = 1.0
    for step, rmse in candidates:
        residual = rmse / max(structural, 1.0)
        support = float(np.clip((0.64 - residual) / 0.54, 0, 1))
        spectral = float(np.clip((1.80 - high_band) / 1.25, 0, 1))
        evidence = min(support, spectral) * float(np.clip(1.12 - noise / 5, 0, 1))
        score = max(score, evidence)
        if evidence >= 0.50:
            factor = float(step)
    return score, factor, {"high_band_ratio": high_band, "resample_rmse": dict(candidates)}


def _watermark(gray: np.ndarray, residual: np.ndarray) -> float:
    if min(gray.shape) < 80:
        return 0.0
    h, w = gray.shape
    edges = np.abs(residual) > 20
    baseline = float(edges[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean())
    support = 0.0
    for corner in (edges[:h // 6, :w // 3], edges[:h // 6, -w // 3:],
                   edges[-h // 6:, :w // 3], edges[-h // 6:, -w // 3:]):
        row_density = corner.mean(axis=1)
        band = float(np.quantile(row_density, 0.9))
        if band > max(0.12, 4 * baseline) and corner.mean() < 0.13:
            support = max(support, min(0.45, band))
    return support


def blockiness(gray: np.ndarray) -> float | None:
    """Ratio of luminance steps on the 8x8 JPEG block grid to steps elsewhere.
    ~1.0 for pixels never JPEG-compressed; clearly >1 when a (possibly lossless) file carries
    JPEG compression history. Only meaningful at native resolution (grid intact)."""
    h, w = gray.shape
    if h < 32 or w < 32:
        return None
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx, by = dx[:, 7::8].mean(), dy[7::8, :].mean()
    ox = np.delete(dx, np.s_[7::8], axis=1).mean()
    oy = np.delete(dy, np.s_[7::8], axis=0).mean()
    return float(((bx + by) / 2) / max(1e-3, (ox + oy) / 2))


def measure_quality(gray_u8: np.ndarray, decoded: DecodedImage) -> QualityMetrics:
    gray = gray_u8.astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=1)
    sharpness = float(laplacian.var())
    residual = gray - cv2.medianBlur(gray, 3)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    flat = gradient <= np.quantile(gradient, 0.35)
    noise = float(np.median(np.abs(residual[flat])) * 1.4826)
    jpeg = estimate_jpeg_quality(decoded.jpeg_quant_tables)
    upscale, factor, details = _detail(gray, laplacian, noise)
    watermark = _watermark(gray, residual)
    # Decoder or metric downsampling can hide the source's interpolation footprint.
    observed = min(gray.shape[1] / decoded.width, gray.shape[0] / decoded.height, 1.0)
    upscale *= min(1.0, observed * 2)
    mp = decoded.width * decoded.height / 1_000_000
    effective_mp = mp / factor ** 2
    score = (34 + 10 * min(3, math.log1p(effective_mp))
             + 7 * min(4, math.log1p(max(0, sharpness - noise ** 2) / 12))
             + ((jpeg - 70) * 0.25 if jpeg is not None else 0))
    score -= 30 * upscale + 14 * watermark + min(12, noise)
    if decoded.analysis_scale >= 0.999:
        details["blockiness"] = blockiness(gray)
    details.update({"analysis_size": list(reversed(gray.shape)), "upscale_factor": factor,
                    "raw_embedded_preview": decoded.raw_embedded_preview})
    return QualityMetrics(float(np.clip(score, 0, 100)), sharpness, noise, jpeg,
                          upscale, watermark, effective_mp, details)
