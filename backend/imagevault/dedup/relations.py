"""Pair relation vocabulary and thumbnail verification."""
from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
import os
import stat

import cv2
import numpy as np
from PIL import Image

from ..media.decode import decode_stream
from ..safety import SafetyError, file_final_path, is_within, open_source_readonly

# Export refuses to use automatic confirmations from older thumbnail-only runs.
LOCAL_VERIFICATION_VERSION = "ws-b-2"


def local_pixel_verifier(conn, settings, report_error, check):
    @lru_cache(maxsize=8)
    def pixels(key):
        rows = conn.execute("""
            SELECT f.path,f.size,f.mtime_ns,s.path AS root FROM files f
            JOIN sources s ON s.id=f.source_id WHERE f.content_id=? AND f.excluded=0
            AND f.status NOT IN ('missing','error') ORDER BY f.id LIMIT 8
        """, (key,))
        for row in rows:
            check()
            try:
                root = Path(row["root"]).absolute()
                with open_source_readonly(row["path"]) as handle:
                    info = os.fstat(handle.fileno())
                    if (not stat.S_ISREG(info.st_mode) or info.st_size != row["size"]
                            or info.st_mtime_ns != row["mtime_ns"]
                            or not is_within(file_final_path(handle), root)):
                        raise ValueError("Source changed since indexing")
                    decoded = decode_stream(handle, Path(row["path"]).suffix,
                                            max_pixels=min(settings.prefs.max_decode_pixels, 45_000_000))
                    after = os.fstat(handle.fileno())
                    if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("Source changed during visual verification")
                image = decoded.image
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                return np.asarray(image.convert("RGBA"))
            except (OSError, ValueError, SafetyError) as exc:
                report_error(row["path"], "verify", str(exc))
        return None

    def compare(a, b, *, upscaled):
        first, second = pixels(a["id"]), pixels(b["id"])
        if first is None or second is None:
            return None
        # Align the same full-frame geometry at the smaller native resolution.
        h, w = min((first.shape[:2], second.shape[:2]), key=lambda dims: dims[0] * dims[1])
        if min(h, w) < 64:
            return None
        aa, bb = (cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) for image in (first, second))
        # Suppress codec ringing and resampler phase differences. An
        # upscaled file has less native detail than its dimensions imply.
        sigma = max(0.8, max(h, w) / 256) if upscaled else 0.8
        # Different native sizes: the larger image was resampled twice (thumbnail + align), so
        # resampler phase/ringing differences grow with the scale ratio. Scale the anti-alias blur
        # with it (capped). Same-size pairs (where retouches/burst frames are judged) are unchanged;
        # localized edits differ by an order of magnitude more than resampling noise.
        ratio = max(first.shape[0] * first.shape[1], second.shape[0] * second.shape[1]) / max(1, h * w)
        if not upscaled and ratio > 1.05:
            sigma = min(2.0, 0.8 * ratio ** 0.5)
        aa, bb = (cv2.GaussianBlur(image, (0, 0), sigma) for image in (aa, bb))
        delta = cv2.absdiff(aa, bb)
        # Overlap tiles so a change at a tile boundary receives equal scrutiny.
        tile = min(h, w, max(8, round(max(h, w) / 24)))
        ys = np.array([*range(0, h - tile, tile // 2), h - tile])[:, None]
        xs = np.array([*range(0, w - tile, tile // 2), w - tile])
        sums = cv2.integral(delta, sdepth=cv2.CV_32S)
        tile_sums = sums[ys + tile, xs + tile] - sums[ys + tile, xs] - sums[ys, xs + tile] + sums[ys, xs]
        return float(tile_sums.max()) / (tile * tile), (11 if upscaled or max(h, w) < 512 else 8)

    return compare


class Relation(StrEnum):
    VISUALLY_IDENTICAL = "visually_identical"
    RECOMPRESSED = "recompressed"
    RESIZED = "resized"
    FORMAT_CONVERTED = "format_converted"
    CROPPED = "cropped"
    EDITED = "edited"
    UPSCALED = "upscaled"
    SIMILAR = "similar"


DUPLICATE_RELATIONS = frozenset({
    Relation.VISUALLY_IDENTICAL, Relation.RECOMPRESSED, Relation.RESIZED,
    Relation.FORMAT_CONVERTED, Relation.UPSCALED,
})


def distance(a, b):
    return (a ^ b).bit_count() if a is not None and b is not None else None


def _stats(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mean_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mean_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    delta = np.abs(mean_a - mean_b)
    ma, mb = mean_a ** 2, mean_b ** 2
    covariance = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mean_a * mean_b
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5) - ma
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mb
    ssim = ((2 * mean_a * mean_b + 6.5025) * (2 * covariance + 58.5225)
            / ((ma + mb + 6.5025) * (va + vb + 58.5225)))
    return float(np.clip(ssim.mean(), -1, 1)), float(delta.mean()), float((delta > 12).mean())


def _features(gray):
    return cv2.ORB_create(nfeatures=750, edgeThreshold=12, fastThreshold=9).detectAndCompute(gray, None)


def _crop(a, b, features_a, features_b):
    ka, da = features_a
    kb, db = features_b
    if da is None or db is None or min(len(da), len(db)) < 12:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in matches if m.distance < 0.73 * n.distance]
    if len(good) < 12:
        return None
    points_a = np.float32([ka[m.queryIdx].pt for m in good])
    points_b = np.float32([kb[m.trainIdx].pt for m in good])
    # Cropping preserves geometry up to scale and translation (small rotation allowed).
    matrix, inliers = cv2.estimateAffinePartial2D(points_a, points_b, method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.5)
    if matrix is None or inliers.sum() < max(10, len(good) * 0.55):
        return None
    mask = inliers.ravel().astype(bool)
    ha, wa = a.shape
    hb, wb = b.shape
    spread = cv2.contourArea(cv2.convexHull(points_a[mask])) / (ha * wa)
    if spread < 0.045:
        return None
    warped = cv2.warpAffine(a, matrix, (wb, hb))
    valid = cv2.warpAffine(np.full_like(a, 255), matrix, (wb, hb))
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT,
                      borderValue=0) == 255
    overlap = float(valid.mean())
    ratio = (wa * ha * float(np.linalg.det(matrix[:, :2]))) / (wb * hb)
    if not (0.42 < overlap and (ratio > 1.20 or ratio < 0.83 or overlap < 0.83)):
        return None
    delta = np.abs(cv2.GaussianBlur(warped, (5, 5), 1).astype(float)
                   - cv2.GaussianBlur(b, (5, 5), 1))[valid]
    if np.mean(delta) > 7 or np.mean(delta > 16) > 0.12:
        return None
    return {"crop_inliers": int(inliers.sum()), "crop_overlap": overlap, "crop_area_ratio": ratio}


def raw_jpeg(a, b):
    return ({a["format"], b["format"]} == {"raw", "jpeg"}
            and a["capture_time"] and a["capture_time"] == b["capture_time"]
            and a["camera_model"] and a["camera_model"] == b["camera_model"]
            and (not a["camera_make"] or not b["camera_make"]
                 or a["camera_make"] == b["camera_make"]))


class ThumbnailVerifier:
    def __init__(self, data_dir, report_error):
        root = Path(data_dir).resolve()

        @lru_cache(maxsize=24)
        def thumbnail(path):
            if not path:
                return None
            resolved = (root / path).resolve()
            if not is_within(resolved, root):
                report_error(path, "verify", "Thumbnail path escapes application data")
                return None
            try:
                with open_source_readonly(resolved) as source:
                    data = source.read(8 * 1024 * 1024 + 1)
                if len(data) > 8 * 1024 * 1024:
                    raise ValueError("Thumbnail exceeds size limit")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError("Invalid thumbnail")
                if max(image.shape[:2]) > 384:
                    scale = 384 / max(image.shape[:2])
                    h, w = image.shape[:2]
                    image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                                       interpolation=cv2.INTER_AREA)
                alpha = None
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                elif image.shape[2] == 4:
                    alpha = image[:, :, 3]
                    opacity = alpha.astype(np.float32)[:, :, None] / 255
                    image = np.rint(image[:, :, :3] * opacity + 127 * (1 - opacity)).astype(np.uint8)
                return image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), alpha
            except (OSError, ValueError, cv2.error) as exc:
                report_error(path, "verify", str(exc))
                return None

        self.thumbnail = thumbnail

        @lru_cache(maxsize=24)
        def features(path):
            return _features(thumbnail(path)[1])

        self.features = features

    def verify(self, a, b):
        ta, tb = self.thumbnail(a["thumb_path"]), self.thumbnail(b["thumb_path"])
        if ta is None or tb is None:
            return None
        color_a, gray_a, alpha_a = ta
        color_b, gray_b, alpha_b = tb
        ratio_a = a["width"] / a["height"]
        ratio_b = b["width"] / b["height"]
        aspect_delta = abs(np.log(ratio_a / ratio_b))
        h = max(16, min(gray_a.shape[0], gray_b.shape[0], 256))
        w = max(16, min(gray_a.shape[1], gray_b.shape[1], 256))
        aa, bb = (cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA) for gray in (gray_a, gray_b))
        ssim, mae, changed = _stats(aa, bb)
        ca, cb = (cv2.GaussianBlur(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA), (9, 9), 2)
                  for c in (color_a, color_b))
        color_delta = float(np.mean(np.abs(ca.astype(np.float32) - cb)))
        alpha_delta = 0.0
        if alpha_a is not None or alpha_b is not None:
            alphas = [cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
                      if alpha is not None else np.full((h, w), 255, np.float32)
                      for alpha in (alpha_a, alpha_b)]
            alpha_delta = float(np.mean(np.abs(alphas[0] - alphas[1])))
        details = {"luma_mae": mae, "changed_fraction": changed, "color_mae": color_delta,
                   "alpha_mae": alpha_delta, "aspect_delta": float(aspect_delta)}
        if max(a["frames"] or 1, b["frames"] or 1) > 1:
            if ssim >= 0.85 and aspect_delta <= 0.04:
                return Relation.SIMILAR, 0.60, ssim, details | {"first_frame_only": True}
            return None
        if (aspect_delta <= 0.04 and ssim >= 0.965 and mae < 2.8
                and changed < 0.018 and color_delta < 4 and alpha_delta < 1.5):
            if {a["format"], b["format"]} == {"raw", "jpeg"}:
                if raw_jpeg(a, b):
                    return Relation.SIMILAR, 0.97, ssim, details | {"raw_jpeg": True}
                return Relation.SIMILAR, 0.60, ssim, details
            if a["format"] != b["format"]:
                relation = Relation.FORMAT_CONVERTED
            elif (a["width"], a["height"]) != (b["width"], b["height"]):
                larger, smaller = sorted((a, b), key=lambda row: row["width"] * row["height"], reverse=True)
                scale = larger["width"] / smaller["width"]
                upscale = larger["upscale_score"] or 0
                if (scale >= 1.10 and upscale >= 0.48
                        and upscale - (smaller["upscale_score"] or 0) >= 0.25):
                    relation = Relation.UPSCALED
                    details["upscaled_id"] = larger["id"]
                else:
                    relation = Relation.RESIZED
            elif a["format"] in {"jpeg", "webp"} and (mae > 0.28 or ssim < 0.997):
                relation = Relation.RECOMPRESSED
            else:
                relation = Relation.VISUALLY_IDENTICAL
            return relation, min(0.999, 0.90 + 0.09 * ssim), ssim, details

        if min(gray_a.shape + gray_b.shape) >= 40:
            crop = _crop(gray_a, gray_b, self.features(a["thumb_path"]), self.features(b["thumb_path"]))
            if crop:
                return Relation.CROPPED, 0.90, ssim, details | crop
            crop = _crop(gray_b, gray_a, self.features(b["thumb_path"]), self.features(a["thumb_path"]))
            if crop:
                return Relation.CROPPED, 0.90, ssim, details | crop

        if aspect_delta <= 0.045:
            delta = aa.astype(np.float32) - bb
            corrected = np.clip(bb.astype(np.float32) + np.median(delta), 0, 255)
            corrected_ssim, corrected_mae, _ = _stats(aa, corrected)
            # A global exposure shift or a localized, high-contrast addition.
            if (abs(float(np.median(delta))) >= 5 and corrected_ssim > 0.97 and corrected_mae < 4
                    or ssim >= 0.83 and 0.012 <= changed <= 0.10
                    and np.mean(np.abs(delta) > 65) >= 0.004
                    and np.mean(np.abs(delta) <= 5) > 0.80):
                return Relation.EDITED, 0.86, ssim, details
            if ssim >= 0.72:
                return Relation.SIMILAR, 0.60, ssim, details
        return None
