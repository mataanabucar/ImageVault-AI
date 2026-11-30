"""Shared media dataclasses (lead-owned contract).

Producer/consumer map:
- media/decode.py      (WS-A) produces DecodedImage
- media/analysis.py    (WS-B) DecodedImage -> ContentAnalysis (visual hashes + quality)
- scanner/pipeline.py  (WS-A) persists ContentAnalysis into `contents`
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class DecodedImage:
    image: Image.Image          # EXIF-orientation-applied; mode RGB, RGBA or L (16-bit sources converted to 8-bit for analysis)
    format: str                 # detected real format: jpeg|png|webp|gif|bmp|tiff|heif|raw|...
    width: int                  # ORIGINAL pixel dims after orientation (before any analysis downscale)
    height: int
    mode: str                   # original PIL mode (e.g. 'RGB', 'I;16', 'P')
    bit_depth: int              # bits per channel of the original
    has_alpha: bool
    frames: int = 1
    analysis_scale: float = 1.0  # image.width / width (decoder may downscale huge images)
    exif: dict[str, Any] = field(default_factory=dict)  # tag-name -> JSON-safe value
    jpeg_quant_tables: list[list[int]] | None = None    # for JPEG quality estimation
    raw_embedded_preview: bool = False                   # True if pixels come from a RAW's embedded JPEG
    icc_profile: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class QualityMetrics:
    quality_score: float        # 0..100 heuristic (NOT a probability)
    sharpness: float            # variance-of-Laplacian on normalized 1024px luminance
    noise: float
    jpeg_quality_est: int | None
    upscale_score: float        # 0..1 heuristic, high => likely artificially upscaled
    watermark_score: float      # 0..1 heuristic
    effective_resolution: float # estimated "genuine detail" megapixels (accounts for upscaling)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContentAnalysis:
    phash: int                  # unsigned 64-bit DCT pHash
    dhash: int                  # unsigned 64-bit difference hash
    pdq: bytes                  # 32-byte PDQ hash
    pdq_quality: int            # 0..100
    color_sig: bytes            # compact color signature (e.g. 4x4 Lab means, uint8)
    quality: QualityMetrics
