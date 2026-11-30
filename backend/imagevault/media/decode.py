"""Identify and decode images from caller-owned read-only streams."""
from __future__ import annotations

import io
import math
import shutil
import tempfile
import warnings
from pathlib import Path
from threading import Lock
from typing import BinaryIO

from PIL import ExifTags, Image, ImageOps
from pillow_heif import register_heif_opener

from .. import safety
from ..config import get_settings
from .types import DecodedImage

register_heif_opener()
_ANALYSIS_PIXELS = 40_000_000
_MEMORY_RAW_LIMIT = 256 * 1024 * 1024
_PIL_LOCK = Lock()
EXTENSIONS = {
    "jpeg": {"jpg", "jpeg", "jpe", "jfif"}, "png": {"png"}, "gif": {"gif"},
    "webp": {"webp"}, "bmp": {"bmp", "dib"}, "tiff": {"tif", "tiff"},
    "heif": {"heic", "heif", "heics", "heifs", "hif"}, "avif": {"avif"},
    "raw": {"raw", "cr2", "cr3", "nef", "nrw", "arw", "sr2", "dng", "orf",
            "rw2", "raf", "pef", "srw", "3fr", "erf", "kdc", "mef", "mos"},
}
IMAGE_EXTENSIONS = set().union(*EXTENSIONS.values())


class DecodeError(ValueError):
    """The stream is unsupported, corrupt or exceeds the configured pixel limit."""


def sniff_format(header: bytes, extension: str = "") -> str | None:
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "webp"
    if header.startswith(b"BM"):
        return "bmp"
    if header.startswith((b"FUJIFILMCCD-RAW", b"IIRO", b"MMOR", b"IIRS", b"IIU\x00")):
        return "raw"
    if header.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")):
        return "raw" if (
            header[8:12] == b"CR\x02\x00" or extension.lower().lstrip(".") in EXTENSIONS["raw"]
        ) else "tiff"
    if header[4:8] == b"ftyp":
        box_end = min(len(header), int.from_bytes(header[:4], "big"))
        brands = {header[8:12], *(header[i:i + 4] for i in range(16, box_end - 3, 4))}
        if b"crx " in brands:
            return "raw"
        if brands & {b"avif", b"avis"}:
            return "avif"
        if brands & {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heif"}:
            return "heif"
    return None


def _json_value(value):
    if isinstance(value, bytes):
        return value[:4096].decode("utf-8", errors="replace").rstrip("\0")
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float) or hasattr(value, "denominator"):
        number = float(value)
        return number if math.isfinite(number) else None
    return str(value)


def _exif(image):
    exif = image.getexif()
    fields = {ExifTags.TAGS.get(tag, str(tag)): _json_value(value)
              for tag, value in exif.items() if tag not in (ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo)}
    fields.update({ExifTags.TAGS.get(tag, str(tag)): _json_value(value)
                   for tag, value in exif.get_ifd(ExifTags.IFD.Exif).items()})
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    if gps:
        fields["GPSInfo"] = {ExifTags.GPSTAGS.get(tag, str(tag)): _json_value(value)
                             for tag, value in gps.items()}
    return fields


def _guard_size(width, height, max_pixels):
    if width * height > max_pixels:
        raise DecodeError(f"Image exceeds the {max_pixels:,}-pixel decode limit")


def _pillow(stream, max_pixels):
    # Pillow's own guard also runs inside Image.open(). This lock protects the
    # temporary preference override while other scanner workers open images.
    with _PIL_LOCK, warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        prior_limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = max_pixels
            return Image.open(stream)
        finally:
            Image.MAX_IMAGE_PIXELS = prior_limit


def _decode_pillow(stream, fmt, max_pixels):
    if fmt == "png":
        with _pillow(stream, max_pixels) as verification:
            verification.verify()
        stream.seek(0)
    with _pillow(stream, max_pixels) as original:
        _guard_size(*original.size, max_pixels)
        exif = _exif(original)
        original_orientation = original.info.get("original_orientation")
        if original_orientation is not None:
            exif["Orientation"] = original_orientation
        mode = original.mode
        depth = original.info.get("bit_depth", 8)
        if fmt == "png":
            stream.seek(24)
            byte = stream.read(1)
            if byte:
                depth = byte[0]
        if fmt == "tiff":
            bits = original.tag_v2.get(258, depth)
            depth = max(bits) if isinstance(bits, tuple) else bits
        if mode.startswith("I;16"):
            depth = 16
        elif mode in ("I", "F") and depth == 8:
            depth = 32
        elif mode == "1":
            depth = 1
        alpha = any(band.upper() == "A" for band in original.getbands()) or "transparency" in original.info
        frames = getattr(original, "n_frames", 1)
        tables = getattr(original, "quantization", None)
        icc = bool(original.info.get("icc_profile"))
        image = ImageOps.exif_transpose(original)
        if image.mode.startswith("I;16") or image.mode in ("I", "F"):
            # Preserve intensity gradients instead of clipping values above 255.
            low, high = image.getextrema()
            divisor = 257 if depth == 16 else max(1, (high - low) / 255)
            offset = 0 if depth == 16 else low
            image = image.convert("I").point(lambda x: (x - offset) / divisor).convert("L")
        elif image.mode not in ("L", "RGB", "RGBA"):
            image = image.convert("RGBA" if alpha else "RGB")
    width, height = image.size
    image = _scale(image)
    return DecodedImage(image, fmt, width, height, mode, depth, alpha, frames,
                        image.width / width, exif,
                        [tables[i] for i in sorted(tables)] if tables else None, icc_profile=icc)


def _scale(image):
    width, height = image.size
    if width * height > _ANALYSIS_PIXELS:
        scale = math.sqrt(_ANALYSIS_PIXELS / (width * height))
        return image.resize((max(1, int(width * scale)), max(1, int(height * scale))),
                            Image.Resampling.LANCZOS, reducing_gap=2)
    return image


def _decode_raw(stream, max_pixels):
    import rawpy

    def render(raw):
        sizes = raw.sizes
        width, height = sizes.width, sizes.height
        bit_depth = int(raw.white_level).bit_length() or 16
        # LibRaw flip codes 5 and 6 rotate a quarter turn.
        if sizes.flip in (5, 6):
            width, height = height, width
        _guard_size(width, height, max_pixels)
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                decoded = _decode_pillow(io.BytesIO(thumb.data), "raw", max_pixels)
                decoded.raw_embedded_preview = True
                decoded.width, decoded.height = width, height
                decoded.bit_depth = bit_depth
                if "Orientation" not in decoded.exif:
                    rotation = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90,
                                6: Image.Transpose.ROTATE_270}.get(sizes.flip)
                    if rotation is not None:
                        decoded.image = decoded.image.transpose(rotation)
                decoded.analysis_scale = decoded.image.width / width
                return decoded
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, DecodeError):
            pass
        image = _scale(Image.fromarray(raw.postprocess(half_size=True, output_bps=8)))
        return DecodedImage(image, "raw", width, height, "RGB", bit_depth, False,
                            analysis_scale=image.width / width)

    stream.seek(0, io.SEEK_END)
    length = stream.tell()
    stream.seek(0)
    if length <= _MEMORY_RAW_LIMIT:
        with rawpy.imread(stream) as raw:
            return render(raw)
    # LibRaw's file-object binding buffers the entire file. Stage large RAWs in
    # an app-owned temporary directory and use LibRaw's file-backed reader.
    settings = get_settings()
    with tempfile.TemporaryDirectory(dir=settings.data_dir.resolve(), prefix="raw-") as directory:
        path = Path(directory) / "image.raw"
        safety.assert_app_owned(path, settings.data_dir.resolve())
        with path.open("xb") as output:
            shutil.copyfileobj(stream, output, 1024 * 1024)
        with rawpy.imread(str(path)) as raw:
            return render(raw)


def decode_stream(stream: BinaryIO, extension="", *, detected_format=None, max_pixels=None) -> DecodedImage:
    limit = max_pixels if max_pixels is not None else get_settings().prefs.max_decode_pixels
    try:
        stream.seek(0)
        fmt = detected_format or sniff_format(stream.read(4096), extension)
        stream.seek(0)
        if fmt is None:
            raise DecodeError("Unrecognized image signature")
        if fmt == "raw":
            return _decode_raw(stream, limit)
        return _decode_pillow(stream, fmt, limit)
    except DecodeError:
        raise
    except Exception as exc:
        raise DecodeError(str(exc) or type(exc).__name__) from exc


def decode_image(data: bytes, extension="", **kwargs) -> DecodedImage:
    return decode_stream(io.BytesIO(data), extension, **kwargs)
