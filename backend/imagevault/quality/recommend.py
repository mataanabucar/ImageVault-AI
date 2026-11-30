"""Rank originals using independent evidence and retain close contenders."""
from __future__ import annotations

import json
import math

from .context import BLOCKY_THRESHOLD

LOSSLESS_FORMATS = frozenset({"png", "tiff", "bmp", "raw"})


def is_lossless(row, ctx: dict | None = None) -> bool:
    return row["format"] in LOSSLESS_FORMATS or (row["format"] == "webp" and bool((ctx or {}).get("webp_lossless")))


def compression_history(row) -> float | None:
    details = json.loads(row["quality_json"] or "{}").get("details", {})
    return details.get("blockiness")


def file_preference(alias: str = "f") -> str:
    """SQL sort for eligible copies of a byte-identical content."""
    return f"""
        CASE {alias}.origin WHEN 'user' THEN 0 WHEN 'uncertain' THEN 1
             WHEN 'unknown' THEN 2 ELSE 3 END,
        coalesce({alias}.origin_score, 0) DESC,
        CASE WHEN lower({alias}.rel_path) LIKE '%backup%' THEN 1 ELSE 0 END,
        {alias}.mtime_ns, length({alias}.rel_path), {alias}.id
    """


def recommend(rows, *, preserve=(), upscaled=(), context: dict | None = None) -> tuple[int, set[int], dict]:
    """Rank group members. ``context`` maps content id -> quality.context.content_context()."""
    context = context or {}
    preserved = set(preserve)
    enlarged = set(upscaled)
    scores = {}
    reasons = {}
    for row in rows:
        key = row["id"]
        metrics = json.loads(row["quality_json"] or "{}")
        mp = (row["width"] or 0) * (row["height"] or 0) / 1_000_000
        detail = metrics.get("effective_resolution", mp)
        upscale = row["upscale_score"] or 0
        if key in enlarged:
            upscale = max(upscale, 0.72)
            detail = min(detail, mp / 4)
        score = 13 * math.log1p(5 * max(0, detail)) - 39 * upscale
        why = [f"Estimated genuine detail {detail:.2f} MP"]
        if upscale >= 0.35:
            why.append("Interpolation evidence reduced the ranking")
        ctx = context.get(key, {})
        jpeg = row["jpeg_quality_est"]
        history = compression_history(row)
        if jpeg is not None:
            score += (jpeg - 75) * 0.31
            why.append(f"Estimated JPEG quality {jpeg}")
        elif is_lossless(row, ctx):
            if history is not None and history >= BLOCKY_THRESHOLD:
                # Lossless container holding previously compressed pixels: no fidelity bonus.
                why.append(f"{row['format'].upper()} file but JPEG/WebP block artifacts (converted from a compressed copy)")
            else:
                score += 9.0  # outranks even q100 JPEG (+7.75) at equal detail and metadata
                why.append(f"Lossless {row['format'].upper()} with no compression artifacts")
        elif row["format"] in {"webp", "avif"}:
            score -= 1.5
            why.append(f"Lossy {row['format'].upper()} (web-optimized encoding)")
        elif row["format"] == "gif":
            score -= 3.0
            why.append("GIF palette encoding")
        if ctx.get("archival"):
            score += 1.5
            why.append("Stored in an archival/original folder")
        elif ctx.get("derivative"):
            score -= 1.5
            why.append("Stored in a web/export/derivative folder")
        camera_metadata = bool(row["capture_time"] and (row["camera_model"] or row["camera_make"]))
        score += 8 if camera_metadata else 1.5 if row["exif_json"] not in (None, "", "{}") else 0
        if camera_metadata:
            why.append("Camera and original capture time in EXIF")
        if row["software"] and not camera_metadata:
            score -= 2
        sharpness = max(0, (row["sharpness"] or 0) - (row["noise"] or 0) ** 2)
        score += min(6, 1.4 * math.log1p(sharpness / 9))
        if sharpness > 20:
            why.append("Strong edge detail after accounting for noise")
        depth = row["bit_depth"] or 8
        score += min(4, max(0, depth - 8) / 2)
        if depth > 8:
            why.append(f"{depth}-bit source")
        if metrics.get("details", {}).get("raw_embedded_preview"):
            score -= 2
            why.append("Detail measured from an embedded RAW preview")
        score -= 16 * (row["watermark_score"] or 0)
        if row["watermark_score"]:
            why.append("Possible watermark reduced the ranking")
        score += min(0.65, math.log1p(row["size"] / 100_000) * 0.2)
        if row["decode_status"] != "ok":
            score -= 100
        scores[key] = round(score, 3)
        reasons[key] = why
    eligible = set(scores) - preserved or set(scores)
    winner = max(eligible, key=lambda key: (scores[key], -key))
    close = {key for key in eligible if scores[winner] - scores[key] < 2.75}
    why = reasons[winner]
    if len(close) > 1:
        why.append("Leading originals have comparable quality")
    return winner, close | preserved, {"reasons": why, "scores": scores, "confident": len(close) == 1}
