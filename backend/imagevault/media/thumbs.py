"""App-owned thumbnail cache."""
from __future__ import annotations

import os
import re
import stat
import tempfile

from PIL import Image

from .. import safety
from ..scanner.identity import is_reparse, open_directory, pin_chain


# NamedTemporaryFile uses eight random characters from this alphabet.
_TEMP_PREFIX = "tmp"
_TEMP_NAME = re.compile(r"tmp[0-9a-z_]{8}\.tmp")


def cleanup_thumbnail_temps(settings):
    """Remove abandoned thumbnail writes after the scan's workers have stopped."""
    thumbs = settings.data_dir.absolute() / "thumbs"
    try:
        with pin_chain(thumbs), os.scandir(thumbs) as shards:
            for shard in shards:
                if re.fullmatch(r"[0-9a-f]{2}", shard.name):
                    _cleanup_shard(shard.path, thumbs.parent)
    except OSError:
        # The cache may not exist or may be inaccessible.
        pass


def _cleanup_shard(path, root):
    try:
        with open_directory(path, pin=True), os.scandir(path) as entries:
            for entry in entries:
                if not _TEMP_NAME.fullmatch(entry.name):
                    continue
                try:
                    info = os.lstat(entry.path)
                    if stat.S_ISREG(info.st_mode) and not is_reparse(info) and info.st_nlink == 1:
                        safety.assert_app_owned(entry.path, root)
                        os.unlink(entry.path)
                except (OSError, safety.SafetyError):
                    continue
    except OSError:
        # A missing or linked shard is ignored.
        pass


def write_thumbnail(decoded, digest, settings, *, in_place=False):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid BLAKE3 digest")
    root = settings.data_dir.resolve()
    relative = f"thumbs/{digest[:2]}/{digest}.webp"
    target = root / relative
    safety.assert_app_owned(target.resolve(), root)
    target.parent.mkdir(parents=True, exist_ok=True)
    image = decoded.image if in_place else decoded.image.copy()
    image.thumbnail((settings.prefs.thumbnail_size,) * 2, Image.Resampling.LANCZOS)
    image.info.clear()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=_TEMP_PREFIX, suffix=".tmp", delete=False,
        ) as output:
            temporary = output.name
            image.save(output, "WEBP", quality=settings.prefs.thumbnail_quality)
        safety.assert_app_owned(target.resolve(), root)
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            safety.assert_app_owned(os.path.realpath(temporary), root)
            os.unlink(temporary)
    return relative
