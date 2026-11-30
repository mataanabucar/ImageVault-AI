"""Rank originals using independent evidence and retain close contenders."""
from __future__ import annotations

import json
import math


def file_preference(alias: str = "f") -> str:
    """SQL sort for eligible copies of a byte-identical content."""
    return f"""
        CASE {alias}.origin WHEN 'user' THEN 0 WHEN 'uncertain' THEN 1
             WHEN 'unknown' THEN 2 ELSE 3 END,
        coalesce({alias}.origin_score, 0) DESC,
        CASE WHEN lower({alias}.rel_path) LIKE '%backup%' THEN 1 ELSE 0 END,
        {alias}.mtime_ns, length({alias}.rel_path), {alias}.id
    """


def recommend(rows, *, preserve=(), upscaled=()) -> tuple[int, set[int], dict]:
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
        jpeg = row["jpeg_quality_est"]
        if jpeg is not None:
            score += (jpeg - 75) * 0.31
            why.append(f"Estimated JPEG quality {jpeg}")
        elif row["format"] in {"raw", "png", "tiff"}:
            score += 2.0
            why.append(f"{row['format'].upper()} source format")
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
