"""Rank originals using independent evidence and pick one archival representative.

Quality preference is deliberately separate from duplicate identity: this module only answers
"which verified copy is the best archival representative?". It never decides whether members
are duplicates; comparable quality therefore never makes a verified duplicate group uncertain.
"""
from __future__ import annotations

import json
import math

from .context import BLOCKY_THRESHOLD

LOSSLESS_FORMATS = frozenset({"png", "tiff", "bmp", "raw"})

# Leading candidates within this many score points are compared with the deterministic tie-break.
CLOSE_GAP = 2.75
# Tie-break order (each axis: higher is better).
TIE_ORDER = ("fidelity", "metadata", "resolution", "compression", "context", "size", "capture")
# (absolute, relative) tolerance per axis at profile tolerance 1.0: differences within it are noise.
_TOL = {"fidelity": (1.0, 0.0), "metadata": (0.0, 0.0), "resolution": (0.0, 0.03),
        "compression": (2.0, 0.0), "context": (0.0, 0.0), "size": (0.0, 0.005), "capture": (0.0, 0.0)}
# Axes on which a non-selected copy being better is a genuine trade-off (not noise or packaging).
_CONFLICT_AXES = ("fidelity", "metadata", "resolution", "compression", "capture")
AXIS_TEXT = {"fidelity": "actual image fidelity", "metadata": "metadata completeness",
             "resolution": "genuine resolution", "compression": "compression quality",
             "context": "original source context", "size": "file size (secondary)",
             "capture": "reliable capture information", "stable": "stable deterministic order",
             "score": "overall fidelity score"}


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


def _within(axis: str, value: float, top: float, tolerance: float) -> bool:
    absolute, relative = _TOL[axis]
    return top - value <= (absolute + relative * abs(top)) * tolerance + 1e-9


def _tie_break(pool: list[int], axes: dict, stable: dict, tolerance: float) -> tuple[int, str]:
    """Successive elimination over TIE_ORDER; unknown values neither win nor lose an axis."""
    for axis in TIE_ORDER:
        known = [axes[k][axis] for k in pool if axes[k][axis] is not None]
        if not known:
            continue
        top = max(known)
        pool = [k for k in pool if axes[k][axis] is None or _within(axis, axes[k][axis], top, tolerance)]
        if len(pool) == 1:
            return pool[0], axis
    return min(pool, key=lambda k: (stable.get(k) or "", k)), "stable"


def better_axes(key: int, than: int, axes: dict, tolerance: float = 1.0) -> list[str]:
    """Axes on which ``key`` is better than ``than`` by more than the noise tolerance."""
    out = []
    for axis in _CONFLICT_AXES:
        a, b = axes[key][axis], axes[than][axis]
        if a is not None and b is not None and a > b and not _within(axis, b, a, tolerance):
            out.append(axis)
    return out


def recommend(rows, *, preserve=(), upscaled=(), context: dict | None = None,
              tolerance: float = 1.0) -> tuple[int, set[int], dict]:
    """Rank group members. ``context`` maps content id -> quality.context.content_context()
    (optionally with ``stable_key``, e.g. the preferred file path, for the final fallback).
    Returns (representative, ids kept by default, recommendation dict)."""
    context = context or {}
    preserved = set(preserve)
    enlarged = set(upscaled)
    scores, reasons, axes, stable = {}, {}, {}, {}
    for row in rows:
        key = row["id"]
        metrics = json.loads(row["quality_json"] or "{}")
        mp = (row["width"] or 0) * (row["height"] or 0) / 1_000_000
        detail = metrics.get("effective_resolution", mp)
        upscale = row["upscale_score"] or 0
        if key in enlarged:
            upscale = max(upscale, 0.72)
            detail = min(detail, mp / 4)
        fidelity = 13 * math.log1p(5 * max(0, detail)) - 39 * upscale
        why = [f"Estimated genuine detail {detail:.2f} MP"]
        if upscale >= 0.35:
            why.append("Interpolation evidence reduced the ranking")
        ctx = context.get(key, {})
        jpeg = row["jpeg_quality_est"]
        history = compression_history(row)
        compression = None
        if jpeg is not None:
            fidelity += (jpeg - 75) * 0.31
            compression = float(jpeg)
            why.append(f"Estimated JPEG quality {jpeg}")
        elif is_lossless(row, ctx):
            if history is not None and history >= BLOCKY_THRESHOLD:
                # Lossless container holding previously compressed pixels: no fidelity bonus.
                why.append(f"{row['format'].upper()} file but JPEG/WebP block artifacts (converted from a compressed copy)")
            else:
                fidelity += 9.0  # outranks even q100 JPEG (+7.75) at equal detail and metadata
                compression = 101.0
                why.append(f"Lossless {row['format'].upper()} with no compression artifacts")
        elif row["format"] in {"webp", "avif"}:
            fidelity -= 1.5
            why.append(f"Lossy {row['format'].upper()} (web-optimized encoding)")
        elif row["format"] == "gif":
            fidelity -= 3.0
            compression = 0.0
            why.append("GIF palette encoding")
        source = 0
        if ctx.get("archival"):
            source = 1
            why.append("Stored in an archival/original folder")
        elif ctx.get("derivative"):
            source = -1
            why.append("Stored in a web/export/derivative folder")
        camera_metadata = bool(row["capture_time"] and (row["camera_model"] or row["camera_make"]))
        has_exif = row["exif_json"] not in (None, "", "{}")
        metadata = 8 if camera_metadata else 1.5 if has_exif else 0
        if camera_metadata:
            why.append("Camera and original capture time in EXIF")
        if row["software"] and not camera_metadata:
            metadata -= 2
        sharpness = max(0, (row["sharpness"] or 0) - (row["noise"] or 0) ** 2)
        fidelity += min(6, 1.4 * math.log1p(sharpness / 9))
        if sharpness > 20:
            why.append("Strong edge detail after accounting for noise")
        depth = row["bit_depth"] or 8
        fidelity += min(4, max(0, depth - 8) / 2)
        if depth > 8:
            why.append(f"{depth}-bit source")
        if metrics.get("details", {}).get("raw_embedded_preview"):
            fidelity -= 2
            why.append("Detail measured from an embedded RAW preview")
        fidelity -= 16 * (row["watermark_score"] or 0)
        if row["watermark_score"]:
            why.append("Possible watermark reduced the ranking")
        if row["decode_status"] != "ok":
            fidelity -= 100
        size_term = min(0.65, math.log1p(row["size"] / 100_000) * 0.2)
        scores[key] = round(fidelity + 1.5 * source + metadata + size_term, 3)
        reasons[key] = why
        axes[key] = {"fidelity": fidelity, "metadata": 2 if camera_metadata else 1 if has_exif else 0,
                     "resolution": max(0.0, detail), "compression": compression, "context": source,
                     "size": float(row["size"] or 0), "capture": 1 if row["capture_time"] else 0}
        stable[key] = ctx.get("stable_key")
    eligible = set(scores) - preserved or set(scores)
    ranked = sorted(eligible, key=lambda key: (-scores[key], key))
    top = ranked[0]
    close = [key for key in ranked if scores[top] - scores[key] < CLOSE_GAP]
    if len(close) == 1:
        winner, decided = top, "score"
    else:
        winner, decided = _tie_break(close, axes, stable, tolerance)
    # Close contenders better than the representative on some real axis are a trade-off: keep them
    # by default. Close contenders equal within noise on every axis are equivalent copies.
    tradeoffs = {key: better_axes(key, winner, axes, tolerance) for key in close if key != winner}
    tradeoffs = {key: found for key, found in tradeoffs.items() if found}
    equivalent = sorted(key for key in close if key != winner and key not in tradeoffs)
    advantages = {key: found for key in eligible - set(close)
                  if (found := better_axes(key, winner, axes, tolerance))}
    why = list(reasons[winner])
    if len(close) > 1:
        if equivalent:
            why.append(f"Equivalent-quality copies; representative chosen by {AXIS_TEXT[decided]}")
        for key, found in sorted(tradeoffs.items()):
            why.append(f"Close contender #{key} has better {', '.join(AXIS_TEXT[a] for a in found)}; kept for review")
    gap = scores[ranked[0]] - scores[ranked[1]] if len(ranked) > 1 else None
    nearest = min((abs(scores[winner] - scores[key]) for key in tradeoffs), default=None)
    preference = 1.0 if nearest is None else round(0.5 + 0.5 * min(1.0, nearest / CLOSE_GAP), 3)
    rec = {"reasons": why, "scores": scores, "confident": not tradeoffs,
           "tie_break": decided if len(close) > 1 else None,
           "equivalent": equivalent, "tradeoffs": {str(k): v for k, v in sorted(tradeoffs.items())},
           "advantages": {str(k): v for k, v in sorted(advantages.items())},
           "quality_gap": round(gap, 3) if gap is not None else None,
           "preference_confidence": preference}
    return winner, {winner} | set(tradeoffs) | preserved, rec
