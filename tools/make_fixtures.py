"""Generate a deterministic synthetic image library in a new or empty directory."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


def _scene(seed: int, motion: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = 960, 640
    y, x = np.mgrid[:h, :w]
    horizon = rng.integers(270, 390)
    sky = np.stack((65 + y * 0.22 + 18 * np.sin(x / 210),
                    113 + y * 0.16 + 15 * np.cos(x / 240),
                    178 + y * 0.1 + 16 * np.sin(x / 300)), axis=-1)
    ground = np.stack((74 + y * 0.10 + 18 * np.sin(x / 65),
                       85 + y * 0.085 + 19 * np.cos(x / 44),
                       42 + y * 0.055 + 13 * np.sin(x / 79)), axis=-1)
    ridge = horizon + 28 * np.sin(x / 110 + seed) + 31 * np.sin(x / 55)
    base = np.where((y < ridge)[..., None], sky, ground)
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    sun = int(rng.integers(90, 860))
    draw.ellipse((sun, 75, sun + 80, 155), fill=(239, 209, 152))
    for _ in range(125):
        cx, cy = rng.integers([16, horizon - 45], [w - 16, h - 12])
        r = rng.integers(4, 40)
        tone = tuple(int(v) for v in rng.integers([30, 50, 20], [160, 155, 91]))
        draw.polygon([(cx, cy - r * 2), (cx - r, cy + r), (cx + r, cy + r)], fill=tone)
        draw.line((cx, cy - r, cx - r // 2, cy + r), fill=tuple(v + 25 for v in tone), width=2)
    for _ in range(7):
        cx, cy = rng.integers([20, 20], [w - 110, 210])
        draw.ellipse((cx, cy, cx + 96, cy + 16), fill=(173, 186, 203))
    pos = 310 + motion
    draw.rounded_rectangle((pos, 447, pos + 146, 510), radius=13, fill=(164, 41, 33))
    draw.rectangle((pos + 32, 433, pos + 96, 461), fill=(74, 110, 126))
    for offset in (18, 103):
        draw.ellipse((pos + offset, 488, pos + offset + 27, 515), fill=(29, 26, 23))
    grain = rng.normal(0, 3.2, (h, w, 1))
    return Image.fromarray((np.asarray(img).astype(float) + grain).clip(0, 255).astype(np.uint8))


def _save(root, rel, image, **kwargs):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    format = kwargs.pop("format", None) or Image.registered_extensions()[path.suffix]
    with path.open("xb") as handle:
        image.save(handle, format=format, **kwargs)


def _bytes(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)


def _encoded(image, format, **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=format, **kwargs)
    return buffer.getvalue()


def make_fixtures(root: Path) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new or empty output directory")
    root.mkdir(parents=True, exist_ok=True)
    original = "Pictures/original.jpg"
    backups = ["Backup 2019/Old PC/Users/Bob/Pictures/original.jpg", "Downloads/renamed.jpg"]
    photo = _scene(23)
    exif = Image.Exif()
    exif[271], exif[272], exif[36867] = "Fixture Camera", "Model A", "2020:06:15 10:12:43"
    data = _encoded(photo, "JPEG", quality=98, exif=exif)
    for path in [original, *backups, "dest_conflicts/original.jpg"]:
        _bytes(root, path, data)
    # Derivatives use the decoded camera file, as they would in a real library.
    photo = Image.open(io.BytesIO(data)).convert("RGB")
    variants = {}
    copies = {}
    for quality in (95, 70, 40):
        path = f"Pictures/recompressed-{quality}.jpg"
        _save(root, path, photo, quality=quality)
        copies[path] = "recompressed"
    resized = "Pictures/resized.jpg"
    _save(root, resized, photo.resize((600, 400), Image.Resampling.LANCZOS), quality=93)
    small_path = "Pictures/small.jpg"
    small_data = _encoded(photo.resize((240, 160), Image.Resampling.LANCZOS), "JPEG", quality=93)
    _bytes(root, small_path, small_data)
    copies.update({resized: "resized", small_path: "resized"})
    small = Image.open(io.BytesIO(small_data)).convert("RGB")
    up = "Pictures/upscaled.jpg"
    _save(root, up, small.resize((1200, 800), Image.Resampling.BICUBIC), quality=95)
    copies[up] = "upscaled"
    for suffix in ("png", "webp"):
        path = f"Pictures/converted.{suffix}"
        _save(root, path, photo, **({"lossless": True} if suffix == "webp" else {}))
        copies[path] = "format_converted"
    for path, image, relation in (
        ("Pictures/cropped.jpg", photo.crop((168, 112, 792, 528)), "cropped"),
        ("Pictures/brightness.jpg", ImageEnhance.Brightness(photo).enhance(1.18), "edited"),
    ):
        _save(root, path, image, quality=95)
        variants[path] = relation
    text = photo.copy()
    draw = ImageDraw.Draw(text)
    draw.rectangle((30, 28, 280, 98), fill=(22, 22, 22))
    draw.text((45, 43), "LANDSCAPE / 23", fill=(255, 255, 255), font_size=28)
    _save(root, "Pictures/text.jpg", text, quality=95)
    variants["Pictures/text.jpg"] = "edited"
    burst = ["Pictures/burst-1.jpg", "Pictures/burst-2.jpg"]
    for path, move in zip(burst, (0, 96)):
        _save(root, path, _scene(57, move), quality=96)
    graphic = Image.new("RGB", (420, 300), (235, 224, 190))
    draw = ImageDraw.Draw(graphic)
    draw.polygon([(90, 222), (210, 40), (334, 222)], fill=(28, 69, 94))
    draw.ellipse((179, 143, 245, 216), fill=(231, 180, 62))
    _save(root, "Artwork/logo.png", graphic)
    _save(root, "Artwork/flat.bmp", Image.new("RGB", (144, 96), (60, 194, 125)))
    _save(root, "Artwork/illustration.png", _scene(31).quantize(colors=18))
    _save(root, "AppData/Roaming/Telegram Desktop/telegram.jpg", _scene(114), quality=89)
    excluded = [
        "Windows/System32/shell.png", "Program Files/App/icons/icon.png",
        "AppData/Local/Google/Chrome/User Data/Default/Cache/cache.png",
        "node_modules/pictures/logo.png", "Steam/steamapps/common/Game/textures/rock.png",
        "dest_conflicts/original.jpg",
    ]
    for path in excluded[:-1]:
        _save(root, path, graphic.resize((64, 48)))
    _bytes(root, "Downloads/wrong-extension.dat", _encoded(_scene(11), "PNG"))
    _bytes(root, "Downloads/corrupt.jpg", b"\xff\xd8\xff invalid jpeg")
    _bytes(root, "Downloads/truncated.jpg", data[:len(data) // 3])
    # TIFF payload with DNG version tags is a metadata fixture, not camera sensor data.
    raw, jpeg = "Pictures/camera-fixture.dng", "Pictures/camera-fixture.jpg"
    raw_scene = _scene(35)
    exif[36867] = "2020:06:15 10:13:03"
    _save(root, raw, raw_scene, format="TIFF", exif=exif, tiffinfo={50706: b"\x01\x04\x00\x00",
                                                                      271: exif[271], 272: exif[272],
                                                                      36867: exif[36867]})
    _save(root, jpeg, raw_scene, quality=97, exif=exif)
    expected = {"exact_groups": [[original, *backups]], "recommended_original": original,
                "duplicates": copies, "variants": variants, "burst": burst, "raw_jpeg": [raw, jpeg],
                "excluded_paths": excluded, "corrupt_paths": ["Downloads/corrupt.jpg", "Downloads/truncated.jpg"],
                "extension_mismatch": "Downloads/wrong-extension.dat"}
    _bytes(root, "expected.json", (json.dumps(expected, indent=2) + "\n").encode("utf-8"))
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        make_fixtures(args.output)
    except ValueError as exc:
        parser.error(str(exc))
