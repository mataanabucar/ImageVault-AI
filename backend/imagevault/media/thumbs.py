"""App-owned thumbnail cache."""
from __future__ import annotations

import os
import re
import tempfile

from PIL import Image

from .. import safety


def write_thumbnail(decoded, digest, settings):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid BLAKE3 digest")
    root = settings.data_dir.resolve()
    relative = f"thumbs/{digest[:2]}/{digest}.webp"
    target = root / relative
    safety.assert_app_owned(target.resolve(), root)
    target.parent.mkdir(parents=True, exist_ok=True)
    image = decoded.image.copy()
    image.thumbnail((settings.prefs.thumbnail_size,) * 2, Image.Resampling.LANCZOS)
    image.info.clear()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as output:
            temporary = output.name
            image.save(output, "WEBP", quality=settings.prefs.thumbnail_quality)
        safety.assert_app_owned(target.resolve(), root)
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            safety.assert_app_owned(os.path.realpath(temporary), root)
            os.unlink(temporary)
    return relative
