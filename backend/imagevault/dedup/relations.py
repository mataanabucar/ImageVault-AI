"""Pair relation vocabulary and thumbnail verification."""
from __future__ import annotations

from collections import OrderedDict
from enum import StrEnum
from pathlib import Path
from threading import Lock
import os
import stat

import cv2
import numpy as np
from PIL import Image

from ..media.decode import decode_stream
from ..safety import SafetyError, file_final_path, is_within, open_source_readonly

# Export refuses to use automatic confirmations from older thumbnail-only runs.
LOCAL_VERIFICATION_VERSION = "ws-b-2"


class _ImageCache:
    """Bounded LRU with serialized loads for images sharing a key.

    With a byte limit, values are tuples of arrays or cached failures.
    """

    def __init__(self, maxsize, *, max_bytes=None):
        self.maxsize = maxsize
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.entries = OrderedDict()
        self.lock = Lock()
        self.load_locks = tuple(Lock() for _ in range(32))

    def get(self, key, load, *args):
        # Hold no cache-wide lock during file I/O or image processing.
        with self.load_locks[hash(key) % len(self.load_locks)]:
            with self.lock:
                if key in self.entries:
                    self.entries.move_to_end(key)
                    return self.entries[key][0]
            value = load(*args)
            size = sum(array.nbytes for array in value) if self.max_bytes is not None and value is not None else 0
            if self.max_bytes is not None and size > self.max_bytes:
                return value
            with self.lock:
                self.entries[key] = value, size
                self.used_bytes += size
                while (len(self.entries) > self.maxsize
                       or self.max_bytes is not None and self.used_bytes > self.max_bytes):
                    _, (_, evicted_size) = self.entries.popitem(last=False)
                    self.used_bytes -= evicted_size
            return value


def local_pixel_verifier(settings, report_error, check, *, cache_bytes):
    cache = _ImageCache(maxsize=8, max_bytes=cache_bytes)
    max_pixels = min(settings.prefs.max_decode_pixels, 45_000_000)

    def pixels(rows):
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
                    decoded = decode_stream(handle, Path(row["path"]).suffix, max_pixels=max_pixels)
                    after = os.fstat(handle.fileno())
                    if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("Source changed during visual verification")
                image = decoded.image
                image.thumbnail((FINE_EDGE, FINE_EDGE), Image.Resampling.LANCZOS)
                # Both cached arrays are read-only views of immutable bytes.
                fine = np.asarray(image.convert("RGBA"))
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                return np.asarray(image.convert("RGBA")), fine
            except (OSError, ValueError, SafetyError) as exc:
                report_error(row["path"], "verify", str(exc))
        return None

    def compare(a_id, b_id, a_sources, b_sources, *, upscaled):
        check()
        first = cache.get(a_id, pixels, a_sources)
        check()
        second = cache.get(b_id, pixels, b_sources)
        check()
        if first is None or second is None:
            return None
        evidence = pixel_evidence(first[0], second[0], upscaled=upscaled)
        check()
        if evidence is None:
            return None
        fine = None if upscaled else fine_evidence(first[1], second[1])
        if fine is not None:
            evidence.update({k: v for k, v in fine.items() if k not in ("components", "variation")})
            evidence["components"].update(fine["components"])
            evidence["variation"] = max(evidence["variation"], fine["variation"])
        return evidence

    return compare


# Bumped whenever pixel_evidence()/fine_evidence() gain or change signals; cached pairs without
# the current version are re-verified.
EVIDENCE_VERSION = 5


def _tile_grid(h, w, divisions=24):
    # Overlap tiles so a change at a tile boundary receives equal scrutiny.
    tile = min(h, w, max(8, round(max(h, w) / divisions)))
    ys = np.array([*range(0, h - tile, tile // 2), h - tile])[:, None]
    xs = np.array([*range(0, w - tile, tile // 2), w - tile])
    return tile, ys, xs


def _tile_means(values, tile, ys, xs):
    """Mean of ``values`` (HxW or HxWxC) over every overlapping tile -> (ny, nx[, C])."""
    # Accumulate in float64 directly from the input to avoid a full-frame cast.
    sums = cv2.integral(values, sdepth=cv2.CV_64F)
    return (sums[ys + tile, xs + tile] - sums[ys + tile, xs] - sums[ys, xs + tile] + sums[ys, xs]) / (tile * tile)


def _ssim_map(a, b):
    mean_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mean_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    ma, mb = mean_a ** 2, mean_b ** 2
    covariance = cv2.GaussianBlur(a * b, (11, 11), 1.5)
    covariance -= mean_a * mean_b
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5)
    va -= ma
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5)
    vb -= mb

    # Reuse the scratch arrays while preserving the SSIM expression's operation order.
    luminance = mean_a
    luminance *= 2
    luminance *= mean_b
    luminance += 6.5025
    covariance *= 2
    covariance += 58.5225
    luminance *= covariance

    ma += mb
    ma += 6.5025
    va += vb
    va += 58.5225
    ma *= va
    luminance /= ma
    return luminance


def _composite(rgba):
    rgb = rgba[..., :3].astype(np.float32)
    if rgba.shape[2] == 4 and rgba[..., 3].min() < 255:
        alpha = rgba[..., 3:4].astype(np.float32) / 255
        rgb = rgb * alpha + 127 * (1 - alpha)
    return rgb


def _ramp(value, low, high):
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def pixel_evidence(first, second, *, upscaled):
    """Full-frame comparison of two decoded images (RGBA arrays, longest edge <= 768).

    Several independent signals, each insensitive to codec noise but sensitive to a different
    kind of real change, so no single perceptual-similarity threshold decides alone:
      tile_ratio      max anti-aliased tile MAE / limit (localized pixel change; legacy hard rule)
      localization    how concentrated the difference is (edits are local, codec noise is diffuse)
      ms_ssim         structural similarity at 3 scales; min_tile_ssim = worst local structure
      edge_mismatch   edges present in one image but not the other (added/removed objects)
      color_shift     global Lab shift (grading); max_tile_de = worst local colour change
      shift_px        phase-correlation translation (re-framing / slight crop + rescale)
    ``variation`` (0 harmless .. 1 meaningful) is the strongest component. Returns None if too small.
    """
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
    limit = 11 if upscaled or max(h, w) < 512 else 8
    ba, bb_ = (cv2.GaussianBlur(image, (0, 0), sigma) for image in (aa, bb))
    delta = cv2.absdiff(ba, bb_)
    tile, ys, xs = _tile_grid(h, w)
    sums = cv2.integral(delta, sdepth=cv2.CV_32S)
    tile_sums = sums[ys + tile, xs + tile] - sums[ys + tile, xs] - sums[ys, xs + tile] + sums[ys, xs]
    max_tile = float(tile_sums.max()) / (tile * tile)
    per_tile = tile_sums.max(axis=-1) / (tile * tile) if tile_sums.ndim == 3 else tile_sums / (tile * tile)
    median_tile = float(np.median(per_tile))

    ca, cb = _composite(aa), _composite(bb)
    la, lb = (cv2.cvtColor(c, cv2.COLOR_RGB2GRAY) for c in (ca, cb))
    # Structure at three scales (fine scale blurred like the tile check to ignore codec noise).
    scales, ga, gb = [], cv2.GaussianBlur(la, (0, 0), sigma), cv2.GaussianBlur(lb, (0, 0), sigma)
    fine_map = _ssim_map(ga, gb)
    for level in range(3):
        if level:
            ga, gb = cv2.pyrDown(ga), cv2.pyrDown(gb)
        if min(ga.shape) < 16:
            break
        scales.append(float(np.clip((fine_map if level == 0 else _ssim_map(ga, gb)).mean(), 0, 1)))
    ms_ssim = float(np.prod(scales) ** (1 / len(scales)))
    min_tile_ssim = float(_tile_means(fine_map, tile, ys, xs).min())

    # Strong edges in one image with not even a weak edge nearby (2 px) in the other: an object
    # was added or removed. Softening (compression, resampling, upscaling) only weakens edges.
    edge_sigma = max(1.2, sigma)
    kernel = np.ones((5, 5), np.uint8)
    strong, weak = [], []
    for g in (la, lb):
        smooth = np.clip(cv2.GaussianBlur(g, (0, 0), edge_sigma), 0, 255).astype(np.uint8)
        strong.append(cv2.Canny(smooth, 40, 120) > 0)
        weak.append(cv2.dilate(cv2.Canny(smooth, 10, 30), kernel) > 0)
    missing = (strong[0] & ~weak[1]) | (strong[1] & ~weak[0])
    edges = int(strong[0].sum() + strong[1].sum())
    edge_mismatch = float(missing.sum()) / edges if edges >= 200 else 0.0
    max_tile_edge = float(_tile_means(missing.view(np.uint8), tile, ys, xs).max())

    # Colour: global grade and regional colour change on coarse tiles (Lab, heavily blurred so
    # chroma noise and detail lost to resampling do not count; small local edits are caught by
    # the structure/localized signals).
    lab_a, lab_b = (cv2.cvtColor(cv2.GaussianBlur(c, (0, 0), max(4.0, 2 * sigma)) / 255, cv2.COLOR_RGB2Lab)
                    for c in (ca, cb))
    diff = lab_a - lab_b
    color_shift = float(np.linalg.norm(diff.reshape(-1, 3).mean(axis=0)))
    coarse, cys, cxs = _tile_grid(h, w, 8)
    np.square(diff, out=diff)
    max_tile_de = float(_tile_means(np.sqrt(diff.sum(-1)), coarse, cys, cxs).max())

    # Composition: translation between frames (a slight re-crop rescaled to the same size).
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(cv2.GaussianBlur(la, (0, 0), 1.0), cv2.GaussianBlur(lb, (0, 0), 1.0), window)
    shift_px = float(np.hypot(dx, dy))
    if shift_px > 0.1 * max(h, w):
        shift_px = 0.0  # correlation failure on near-flat content; the other signals decide

    tile_ratio = max_tile / limit
    localization = max_tile / (median_tile + 0.5)
    components = {
        # Pixel magnitude alone rises with compression strength, so below the hard legacy limit it
        # only counts when concentrated: codec noise is diffuse (localization ~1-3.6 measured on
        # q30..q95, resized, upscaled and format-converted copies), edits are local (>= ~4).
        "tile": 1.0 if tile_ratio > 1.0 else 0.0,
        "localized": min(_ramp(localization, 3.0, 6.0), _ramp(tile_ratio, 0.25, 0.6)),
        "structure": max(_ramp(0.985 - ms_ssim, 0.0, 0.04), _ramp(0.93 - min_tile_ssim, 0.0, 0.15)),
        # Measured 0.000 on every codec/resample case; 0.03-0.12 for added/removed/moved objects.
        "edges": max(_ramp(edge_mismatch, 0.01, 0.08), _ramp(max_tile_edge, 0.025, 0.10)),
        "color": max(_ramp(color_shift, 1.5, 4.0), _ramp(max_tile_de, 3.0, 7.0)),
        # Smooth images show a ~0.5 px phase-correlation baseline even when identical.
        "composition": _ramp(shift_px, 1.0, 2.0),
    }
    variation = max(components.values())
    r = lambda value: round(float(value), 4)  # noqa: E731
    return {"max_tile_mae": max_tile, "tile_limit": limit, "tile_ratio": r(tile_ratio),
            "median_tile_mae": r(median_tile), "localization": r(localization),
            "ms_ssim": r(ms_ssim), "min_tile_ssim": r(min_tile_ssim), "edge_mismatch": r(edge_mismatch),
            "max_tile_edge": r(max_tile_edge), "color_shift": r(color_shift), "max_tile_de": r(max_tile_de),
            "shift_px": r(shift_px), "components": {k: r(v) for k, v in components.items()},
            "variation": r(variation), "evidence": EVIDENCE_VERSION}


FINE_EDGE = 2048  # longest edge of the fine-detail comparison for same-size pairs


def fine_evidence(first, second):
    """Detail-scale comparison (longest edge <= FINE_EDGE) for same-size pairs, so edits too small
    to survive the 768 px overview (a spot, a changed digit, small text) are not mistaken for
    codec noise. Fixed ~32 px tiles keep a small change from being diluted. Returns None when the
    pair is not the same size or the overview already ran at native resolution."""
    (ha, wa), (hb, wb) = first.shape[:2], second.shape[:2]
    if max(ha * wa, hb * wb) > 1.05 * min(ha * wa, hb * wb) or max(ha, wa, hb, wb) <= 1.3 * 768:
        return None
    h, w = min(ha, hb), min(wa, wb)
    la, lb = (cv2.cvtColor(_composite(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                                      if image.shape[:2] != (h, w) else image), cv2.COLOR_RGB2GRAY)
              for image in (first, second))
    ga, gb = cv2.GaussianBlur(la, (0, 0), 1.0), cv2.GaussianBlur(lb, (0, 0), 1.0)
    tile, ys, xs = _tile_grid(h, w, max(24, round(max(h, w) / 32)))
    per_tile = _tile_means(np.abs(ga - gb), tile, ys, xs)
    max_tile, median_tile = float(per_tile.max()), float(np.median(per_tile))
    localization = max_tile / (median_tile + 0.5)
    min_tile_ssim = float(_tile_means(_ssim_map(ga, gb), tile, ys, xs).min())
    kernel = np.ones((5, 5), np.uint8)
    strong, weak = [], []
    for g in (la, lb):
        smooth = np.clip(cv2.GaussianBlur(g, (0, 0), 1.2), 0, 255).astype(np.uint8)
        strong.append(cv2.Canny(smooth, 40, 120) > 0)
        weak.append(cv2.dilate(cv2.Canny(smooth, 10, 30), kernel) > 0)
    missing = (strong[0] & ~weak[1]) | (strong[1] & ~weak[0])
    max_tile_edge = float(_tile_means(missing.view(np.uint8), tile, ys, xs).max())
    components = {
        "fine_localized": min(_ramp(localization, FINE_LOC[0], FINE_LOC[1]), _ramp(max_tile, FINE_MAG[0], FINE_MAG[1])),
        "fine_structure": _ramp(FINE_SSIM[0] - min_tile_ssim, 0.0, FINE_SSIM[1]),
        "fine_edges": _ramp(max_tile_edge, FINE_EDGES[0], FINE_EDGES[1]),
    }
    r = lambda value: round(float(value), 4)  # noqa: E731
    return {"fine_size": [w, h], "fine_max_tile": r(max_tile), "fine_localization": r(localization),
            "fine_min_tile_ssim": r(min_tile_ssim), "fine_max_tile_edge": r(max_tile_edge),
            "components": {k: r(v) for k, v in components.items()}, "variation": r(max(components.values()))}


# Ramps (start, full) for fine_evidence. Measured on q30..q95 JPEG, lossy WebP and PNG->JPEG copies
# of photo, smooth-portrait and document content: localization <= 2.5, worst-tile SSIM >= 0.957,
# edge mismatch 0; real q71 re-encodes reach a 3.1 grey-level local tile difference with intact
# structure (library group #144). A 12 px spot, changed digit or 14 px text: 4.5-9.4 grey levels,
# localization 5-13, SSIM 0.67-0.88.
FINE_LOC, FINE_MAG, FINE_SSIM, FINE_EDGES = (3.0, 7.0), (3.5, 6.0), (0.93, 0.12), (0.02, 0.08)


SIGNAL_LABELS = {
    "tile": "localized pixel change", "localized": "change concentrated in one area",
    "structure": "structural difference", "edges": "edges added or removed",
    "color": "colour/tone change", "composition": "framing shift or crop",
    "fine_localized": "small localized change at full detail", "fine_structure": "small structural change at full detail",
    "fine_edges": "small detail added or removed",
}


def strongest_signal(details: dict) -> str | None:
    components = details.get("components") or {}
    if not components:
        return None
    key = max(components, key=components.get)
    return f"{SIGNAL_LABELS.get(key, key)} ({components[key]:.2f})" if components[key] > 0 else None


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

        def load_thumbnail(path):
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

        thumbnails = _ImageCache(maxsize=24)
        features = _ImageCache(maxsize=24)
        self.thumbnail = lambda path: thumbnails.get(path, load_thumbnail, path)
        self.features = lambda path, gray: features.get(path, _features, gray)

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
            features_a = self.features(a["thumb_path"], gray_a)
            features_b = self.features(b["thumb_path"], gray_b)
            crop = _crop(gray_a, gray_b, features_a, features_b)
            if crop:
                return Relation.CROPPED, 0.90, ssim, details | crop
            crop = _crop(gray_b, gray_a, features_b, features_a)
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
