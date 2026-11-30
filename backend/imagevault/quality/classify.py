"""Archival-master / derivative classification of duplicate-group members.

Pure function over already-verified group data; nothing is decided here that touches files.
"Redundant" classes may be excluded from the consolidated archive (copy-only export) after an
explicit user review. Exclusion from the archive never removes or modifies a source file.
Confidence values are heuristic (uncalibrated).
"""
from __future__ import annotations

import json

from .context import BLOCKY_THRESHOLD
from .recommend import compression_history, is_lossless

ARCHIVAL_MASTER = "archival_master"
COMPRESSED = "compressed_derivative"
WEB_OPTIMIZED = "web_optimized_derivative"
RESIZED = "resized_derivative"
UPSCALED = "upscaled_derivative"
EXACT = "exact_duplicate"
VARIANT = "meaningful_variant"
UNCERTAIN = "uncertain_match"

CLASSES = (ARCHIVAL_MASTER, COMPRESSED, WEB_OPTIMIZED, RESIZED, UPSCALED, EXACT, VARIANT, UNCERTAIN)
REDUNDANT = frozenset({COMPRESSED, WEB_OPTIMIZED, RESIZED, UPSCALED, EXACT})
_VARIANT_RELATIONS = frozenset({"cropped", "edited", "similar"})


def _pixels(m) -> int:
    return (m.get("width") or 0) * (m.get("height") or 0)


def _has_camera_meta(m) -> bool:
    return bool(m.get("capture_time") and (m.get("camera_model") or m.get("camera_make")))


def _has_exif(m) -> bool:
    return m.get("exif_json") not in (None, "", "{}")


def _web_signal(m, master, ctx) -> str | None:
    if m.get("format") in ("webp", "avif") and not ctx.get("webp_lossless"):
        return f"lossy {m['format'].upper()} encoding"
    if ctx.get("web"):
        return "stored in a web delivery folder"
    if (not is_lossless(m, ctx) and _has_exif(master) and not _has_exif(m)
            and _pixels(m) and m.get("size", 0) / _pixels(m) < 0.25):
        return "metadata stripped and aggressively compressed"
    return None


def classify_group(group: dict, members: list[dict], contexts: dict[int, dict]) -> dict[int, dict]:
    """Return {content_id: {classification, confidence, reasons, redundant}} for a visual group.

    ``group``: dup_groups row dict (+ 'effective_status'); ``members``: content rows with
    relation/similarity/role; ``contexts``: content_id -> quality.context.content_context().
    """
    rec = json.loads(group.get("recommendation_json") or "{}")
    scores = {int(k): v for k, v in rec.get("scores", {}).items()}
    status = group.get("effective_status") or group.get("status")
    master_id = group.get("recommended_content_id")
    master = next((m for m in members if m["id"] == master_id), None)
    base_conf = float(group.get("confidence") or 0)
    out: dict[int, dict] = {}
    if master is None:
        return {m["id"]: {"classification": UNCERTAIN, "confidence": 0.0, "reasons": ["No recommended master"],
                          "redundant": False} for m in members}
    confident = bool(rec.get("confident")) and status in ("confirmed", "reviewed")
    for m in members:
        key, ctx = m["id"], contexts.get(m["id"], {})
        relation, role = m.get("relation"), m.get("role")
        similarity = m.get("similarity")
        reasons: list[str] = []
        if key == master_id:
            if confident:
                cls, conf = ARCHIVAL_MASTER, base_conf
                reasons = list(rec.get("reasons", []))[:4]
            else:
                cls, conf = UNCERTAIN, base_conf * 0.5
                reasons = ["Leading versions have comparable fidelity; keep for review"]
        elif role == "variant" or relation in _VARIANT_RELATIONS:
            cls, conf = VARIANT, 1.0
            reasons = [f"Meaningful variant ({relation or 'variant'}): different content is preserved"]
        elif not confident or role == "keep":
            cls, conf = UNCERTAIN, base_conf * 0.5
            reasons = ["Fidelity too close to the master to decide automatically"]
        else:
            gap = scores.get(master_id, 0) - scores.get(key, 0)
            evidence = 0.7 + 0.3 * min(1.0, max(0.0, gap) / 8)
            conf = min(base_conf, similarity if similarity is not None else base_conf) * evidence
            ratio = _pixels(m) / max(1, _pixels(master))
            web = _web_signal(m, master, ctx)
            history = compression_history(m)
            if relation == "upscaled" or ratio > 1.03:
                cls = UPSCALED
                reasons.append(f"Larger pixel size ({m.get('width')}×{m.get('height')}) without more genuine detail")
            elif ratio < 0.97 or relation == "resized":
                cls = WEB_OPTIMIZED if web else RESIZED
                reasons.append(f"Smaller copy ({m.get('width')}×{m.get('height')} vs "
                               f"{master.get('width')}×{master.get('height')})")
                if web:
                    reasons.append(f"Web-optimized: {web}")
            elif (similarity is not None and similarity >= 0.999 and is_lossless(m, ctx)
                  and is_lossless(master, contexts.get(master_id)) and (history or 1.0) < BLOCKY_THRESHOLD):
                cls = EXACT
                reasons.append("Pixel-identical lossless re-encode")
            elif web:
                cls = WEB_OPTIMIZED
                reasons.append(f"Same dimensions; web-optimized: {web}")
            else:
                cls = COMPRESSED
                q = m.get("jpeg_quality_est")
                reasons.append("Same dimensions, lossy re-encode" + (f" (JPEG quality ≈{q})" if q else ""))
            if _has_camera_meta(master) and not _has_camera_meta(m):
                reasons.append("Original capture metadata missing")
            if gap > 0:
                reasons.append(f"Master fidelity score higher by {gap:.1f}")
        if ctx.get("protected"):
            reasons.append(f"Protected: {ctx.get('protected_reason')}")
        out[key] = {"classification": cls, "confidence": round(max(0.0, min(1.0, conf)), 3),
                    "reasons": reasons, "redundant": cls in REDUNDANT}
    return out
