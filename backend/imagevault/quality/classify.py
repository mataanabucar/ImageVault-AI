"""Archival-master / derivative classification of duplicate-group members.

Pure function over already-verified group data; nothing is decided here that touches files.
"Redundant" classes may be excluded from the consolidated archive (copy-only export) after an
explicit user review. Exclusion from the archive never removes or modifies a source file.
Confidence values are heuristic (uncalibrated).
"""
from __future__ import annotations

import json

from .context import BLOCKY_THRESHOLD
from .recommend import AXIS_TEXT, compression_history, is_lossless

EXPLANATIONS_VERIFIED = "Verified duplicate; higher-fidelity original selected"
EXPLANATIONS_UNCERTAIN = "Insufficient evidence; manual review required"

ARCHIVAL_MASTER = "archival_master"
COMPRESSED = "compressed_derivative"
WEB_OPTIMIZED = "web_optimized_derivative"
RESIZED = "resized_derivative"
UPSCALED = "upscaled_derivative"
EXACT = "exact_duplicate"
EQUIVALENT = "equivalent_quality_duplicate"
VARIANT = "meaningful_variant"
UNCERTAIN = "uncertain_match"

CLASSES = (ARCHIVAL_MASTER, COMPRESSED, WEB_OPTIMIZED, RESIZED, UPSCALED, EXACT, EQUIVALENT, VARIANT, UNCERTAIN)
REDUNDANT = frozenset({COMPRESSED, WEB_OPTIMIZED, RESIZED, UPSCALED, EXACT, EQUIVALENT})
_VARIANT_RELATIONS = frozenset({"cropped", "edited", "similar"})
_SAME_FRAME_RELATIONS = frozenset({"recompressed", "format_converted", "visually_identical"})
# Redundancy confidence cap for a close contender that beats the master on some quality axis:
# below the default bulk-review threshold, so it is never bulk-excluded unless the user asks.
_TRADEOFF_CAP = 0.85
_PROTECTIVE_AXES = frozenset({"metadata", "capture", "fidelity", "resolution"})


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


def _derivative(m, master, ctx, master_ctx, similarity, equivalent):
    """Class + first reason for a verified, non-preferred duplicate of ``master``."""
    ratio = _pixels(m) / max(1, _pixels(master))
    relation = m.get("relation")
    web = _web_signal(m, master, ctx)
    reasons = []
    if relation == "upscaled" or ratio > 1.03:
        cls = UPSCALED
        reasons.append(f"Larger pixel size ({m.get('width')}×{m.get('height')}) without more genuine detail")
    elif ratio < 0.97 or relation == "resized":
        cls = WEB_OPTIMIZED if web else RESIZED
        reasons.append(f"Verified {'web-optimized' if web else 'resized'} derivative ({m.get('width')}×"
                       f"{m.get('height')} vs {master.get('width')}×{master.get('height')})")
        if web:
            reasons.append(f"Web-optimized: {web}")
    elif (similarity is not None and similarity >= 0.999 and is_lossless(m, ctx)
          and is_lossless(master, master_ctx) and (compression_history(m) or 1.0) < BLOCKY_THRESHOLD):
        cls = EXACT
        reasons.append("Pixel-identical lossless re-encode")
    elif equivalent and (relation in _SAME_FRAME_RELATIONS or relation is None):
        cls = EQUIVALENT
        reasons.append("Verified duplicate; equivalent quality (the master was chosen by a deterministic "
                       "tie-break, either copy preserves the image)")
    elif web:
        cls = WEB_OPTIMIZED
        reasons.append(f"Verified compressed derivative; web-optimized: {web}")
    else:
        cls = COMPRESSED
        q = m.get("jpeg_quality_est")
        reasons.append("Verified compressed derivative: same dimensions, lossy re-encode"
                       + (f" (JPEG quality ≈{q})" if q else ""))
    return cls, reasons


def _legacy_classify(rec, status, members, master, master_id, contexts, base_conf):
    """Groups produced before decision_version 2 (quality ties were reported as uncertain).
    Kept until the next duplicate analysis re-decides them from cached evidence."""
    scores = {int(k): v for k, v in rec.get("scores", {}).items()}
    confident = bool(rec.get("confident")) and status in ("confirmed", "reviewed")
    stale = "Decided by an older analysis; re-run duplicate analysis to re-evaluate"
    out = {}
    for m in members:
        key, ctx = m["id"], contexts.get(m["id"], {})
        relation, role, similarity = m.get("relation"), m.get("role"), m.get("similarity")
        if key == master_id:
            if confident:
                cls, conf, reasons = ARCHIVAL_MASTER, base_conf, list(rec.get("reasons", []))[:4]
            else:
                cls, conf, reasons = UNCERTAIN, base_conf * 0.5, ["Leading versions have comparable fidelity", stale]
        elif role == "variant" or relation in _VARIANT_RELATIONS:
            cls, conf = VARIANT, 1.0
            reasons = [f"Meaningful variant ({relation or 'variant'}): different content is preserved"]
        elif not confident or role == "keep":
            cls, conf, reasons = UNCERTAIN, base_conf * 0.5, ["Fidelity close to the master", stale]
        else:
            gap = scores.get(master_id, 0) - scores.get(key, 0)
            conf = min(base_conf, similarity if similarity is not None else base_conf) * (
                0.7 + 0.3 * min(1.0, max(0.0, gap) / 8))
            cls, reasons = _derivative(m, master, ctx, contexts.get(master_id), similarity, False)
        if ctx.get("protected"):
            reasons.append(f"Protected: {ctx.get('protected_reason')}")
        out[key] = {"classification": cls, "confidence": round(max(0.0, min(1.0, conf)), 3),
                    "reasons": reasons, "redundant": cls in REDUNDANT}
    return out


def classify_group(group: dict, members: list[dict], contexts: dict[int, dict]) -> dict[int, dict]:
    """Return {content_id: {classification, confidence, reasons, redundant}} for a visual group.

    ``group``: dup_groups row dict (+ 'effective_status'); ``members``: content rows with
    relation/similarity/role; ``contexts``: content_id -> quality.context.content_context().

    Three independent questions, answered separately:
      identity   is this member the same image as the master? (verified pair confidence)
      variation  does it differ meaningfully? (pixel evidence verdict; variants are never redundant)
      preference which copy is the better archival representative? (recommend(); ties are resolved
                 deterministically and never make a verified duplicate uncertain)
    """
    rec = json.loads(group.get("recommendation_json") or "{}")
    status = group.get("effective_status") or group.get("status")
    master_id = group.get("recommended_content_id")
    master = next((m for m in members if m["id"] == master_id), None)
    base_conf = float(group.get("confidence") or 0)
    if master is None:
        return {m["id"]: {"classification": UNCERTAIN, "confidence": 0.0,
                          "reasons": [EXPLANATIONS_UNCERTAIN, "No recommended master"],
                          "redundant": False} for m in members}
    if (rec.get("decision_version") or 0) < 2:
        return _legacy_classify(rec, status, members, master, master_id, contexts, base_conf)
    scores = {int(k): v for k, v in rec.get("scores", {}).items()}
    decision = rec.get("decision")
    # A stale automatic confirmation (older verifier) is downgraded by the API to 'uncertain'.
    verified = status in ("confirmed", "reviewed") and decision not in ("insufficient_evidence",
                                                                        "meaningful_variation")
    info = rec.get("members", {})
    equivalent = set(rec.get("equivalent", []))
    tradeoffs = {int(k): v for k, v in rec.get("tradeoffs", {}).items()}
    advantages = {int(k): v for k, v in rec.get("advantages", {}).items()}
    out: dict[int, dict] = {}
    for m in members:
        key, ctx = m["id"], contexts.get(m["id"], {})
        relation, role, similarity = m.get("relation"), m.get("role"), m.get("similarity")
        evidence = info.get(str(key), {})
        if key == master_id:
            if verified:
                cls, conf = ARCHIVAL_MASTER, base_conf
                reasons = [rec.get("explanation") or EXPLANATIONS_VERIFIED, *list(rec.get("reasons", []))[1:4]]
            else:
                cls, conf = UNCERTAIN, base_conf * 0.5
                reasons = [rec.get("explanation") or EXPLANATIONS_UNCERTAIN]
        elif role == "variant" or relation in _VARIANT_RELATIONS:
            cls, conf = VARIANT, 1.0
            reasons = [f"Meaningful visual differences detected ({relation or 'variant'}); different content is "
                       "preserved"]
        elif not verified:
            cls, conf = UNCERTAIN, base_conf * 0.5
            signal = evidence.get("signal")
            if key in set(rec.get("ambiguous", [])):
                reasons = [EXPLANATIONS_UNCERTAIN, f"Possible meaningful change: {signal or 'evidence incomplete'}"]
            else:
                reasons = [EXPLANATIONS_UNCERTAIN, "Another member of this group needs review"]
        else:
            # Redundancy confidence = verified identity, discounted in full by any residual
            # variation (only near-zero-variation copies reach the default bulk threshold).
            identity = float(evidence.get("identity") or min(base_conf, similarity or base_conf))
            variation = float(evidence.get("variation") or 0.0)
            conf = min(base_conf, identity) * (1 - variation)
            cls, reasons = _derivative(m, master, ctx, contexts.get(master_id), similarity, key in equivalent)
            gap = scores.get(master_id, 0) - scores.get(key, 0)
            better = tradeoffs.get(key) or advantages.get(key)
            if better:
                # Not a quality tie: the master wins overall but this copy is better on some axis.
                # Holding information the master lacks (capture metadata, detail, fidelity) is
                # never bulk-excluded by default; a better compression setting alone on a decisively
                # worse copy only discounts the confidence.
                if key in tradeoffs or set(better) & _PROTECTIVE_AXES:
                    conf = min(conf, _TRADEOFF_CAP)
                else:
                    conf *= 0.85 + 0.15 * min(1.0, gap / 8)
                reasons.append(f"Better {', '.join(AXIS_TEXT[a] for a in better)} than the master"
                               + ("; kept by default, review before excluding" if key in tradeoffs else ""))
            elif gap > 0 and cls != EQUIVALENT:
                reasons.append(f"Master fidelity score higher by {gap:.1f}")
            if _has_camera_meta(master) and not _has_camera_meta(m):
                reasons.append("Original capture metadata missing")
        if ctx.get("protected"):
            reasons.append(f"Protected: {ctx.get('protected_reason')}")
        out[key] = {"classification": cls, "confidence": round(max(0.0, min(1.0, conf)), 3),
                    "reasons": reasons, "redundant": cls in REDUNDANT}
    return out

