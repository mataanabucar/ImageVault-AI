"""Installed weight files and per-library model selection."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .. import safety
from ..config import get_settings
from ..db.database import connect
from . import registry
from .models import manager, model_lock

DETECTOR = "torchvision/fasterrcnn_mobilenet_v3_large_fpn"
FACES = "opencv/yunet+sface"
DETECTOR_FILE = "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
FACE_FILES = (
    "face_detection_yunet_2026may.onnx",
    "face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx",
)
REVISIONS = {
    "google/siglip2-base-patch16-224": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "google/siglip2-base-patch16-384": "f775b65a79762255128c981547af89addcfe0f88",
    "florence-community/Florence-2-base": "00921df66db728a9ceb750f5eca43e5c203a2051",
    "florence-community/Florence-2-large": "4271c66b88cdbc05735372ec13b2360108de5317",
}
DEFAULTS = {"classifier": "google/siglip2-base-patch16-224", "captions": "florence-community/Florence-2-base"}


def selected(role, conn=None):
    if conn is None:
        db_path = get_settings().db_path
        if not db_path.is_file():
            return DEFAULTS[role]
        with closing(connect(db_path, readonly=True)) as db:
            return selected(role, db)
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (f"ai_model:{role}",)).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        return DEFAULTS[role]
    if row:
        model_id = json.loads(row[0])
        entry = registry.get(model_id)
        if entry and entry["role"] == role and model_id in REVISIONS:
            return model_id
    return DEFAULTS[role]


def hub_dir():
    # Always inside models_dir (never HF_HOME): installs/removals and test fixtures must stay in app storage.
    return get_settings().models_dir / "hf" / "hub"


def model_paths(model_id):
    root = get_settings().models_dir
    if model_id == DETECTOR:
        return [root / "torch" / "checkpoints" / DETECTOR_FILE]
    if model_id == FACES:
        return [root / "faces" / file for file in FACE_FILES]
    return [hub_dir() / ("models--" + model_id.replace("/", "--"))]


def installed(model_id):
    paths = model_paths(model_id)
    if model_id == DETECTOR:
        return paths[0].is_file()
    if model_id == FACES:
        return any(p.is_file() for p in paths[:2]) and paths[2].is_file()
    snapshots = paths[0] / "snapshots"
    revision = REVISIONS.get(model_id)
    candidates = [snapshots / revision] if revision else snapshots.glob("*")
    return any(
        all((p / f).is_file() for f in ("config.json", "preprocessor_config.json", "tokenizer.json"))
        and any(p.glob("model*.safetensors")) and all(f.is_file() for f in p.glob("model*.safetensors"))
        for p in candidates
    )


def model_size(paths):
    size = 0
    for path in paths:
        files = path.rglob("*") if path.is_dir() else (path,)
        for file in files:
            if not file.is_symlink() and file.is_file():
                try:
                    size += file.stat().st_size
                except FileNotFoundError:
                    continue
    return size


def active_models(conn):
    prefs = get_settings().prefs
    active = {selected(role, conn) for role in DEFAULTS} | {DETECTOR}
    if prefs.face_grouping_enabled or prefs.workflow_faces:
        active.add(FACES)
    return active


def overview(conn):
    active = active_models(conn)
    loaded = set(manager().loaded())
    shared = get_settings().models_shared_readonly
    result = []
    for entry in registry.models_overview():
        model_id = entry["id"]
        size = model_size(model_paths(model_id))
        entry.update(installed=installed(model_id), size_bytes=size, loaded=model_id in loaded,
                     active=model_id in active, removable=bool(size and not shared and model_id not in active))
        entry.pop("revision", None)
        entry.pop("download_gb", None)
        result.append(entry)
    return result


def installable(model_id):
    return model_id in REVISIONS or model_id in {DETECTOR, FACES}


def install(model_id, ctx):
    with model_lock:
        if installed(model_id):
            return
        if model_id in REVISIONS:
            from huggingface_hub import snapshot_download
            safety.assert_app_owned(hub_dir().resolve(), get_settings().models_dir)
            safety.assert_app_owned(model_paths(model_id)[0].resolve(), get_settings().models_dir)
            _assert_no_reparse_points(hub_dir())
            snapshot_download(model_id, revision=REVISIONS[model_id], cache_dir=hub_dir(),
                              allow_patterns=["*.json", "*.safetensors", "merges.txt", "*.model", "vocab.*"])
        elif model_id == DETECTOR:
            from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights
            download_file(FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT.url, model_paths(model_id)[0], ctx)
        elif model_id == FACES:
            new, old, recognition = model_paths(model_id)
            for path, subfolder in ((old, "face_detection_yunet"), (recognition, "face_recognition_sface")):
                if path != old or not new.is_file():
                    url = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{subfolder}/{path.name}"
                    download_file(url, path, ctx)
        else:
            raise ValueError("Model is not supported for installation")
        if not installed(model_id):
            raise RuntimeError("Model download did not produce a complete installation")


def _assert_no_reparse_points(root):
    """Refuse to install into a model cache containing junctions/symlinks (safety review): the Hugging Face
    downloader writes blobs and deletes lock files through child folders that are not checked individually,
    so a planted `blobs` or `.locks` junction could redirect writes/deletions outside models_dir."""
    root = Path(root)
    pending = [root]
    for parent in (root, *root.parents):
        if parent == Path(parent.anchor) or not safety.is_within(parent, get_settings().models_dir):
            break
        if parent.exists() and safety.is_reparse(parent.lstat()):
            raise safety.SafetyError(f"Model cache path is a junction or link: {parent}")
    while pending:
        folder = pending.pop()
        try:
            entries = list(os.scandir(folder))
        except FileNotFoundError:
            continue
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if safety.is_reparse(info):
                # HF's own file symlinks (snapshots -> blobs, Developer Mode) stay inside the cache: allowed and
                # not descended into. Directory links/junctions or anything resolving elsewhere: refused.
                if (entry.is_symlink() and not entry.is_dir(follow_symlinks=False)
                        and not os.path.isdir(entry.path)
                        and safety.is_within(os.path.realpath(entry.path), get_settings().models_dir)):
                    continue
                raise safety.SafetyError(f"Model cache contains a junction or link: {entry.path}")
            if entry.is_dir(follow_symlinks=False):
                pending.append(entry.path)


def download_file(url, path, ctx):
    safety.assert_app_owned(path.resolve(), get_settings().models_dir)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            with urlopen(url, timeout=30) as response:
                total = int(response.headers.get("Content-Length", "0"))
                while block := response.read(1024 * 1024):
                    ctx.check()
                    temp.write(block)
                    ctx.progress(add_bytes=len(block), stage="model_install")
            size = temp.tell()
            if size < 1024 or (total and size != total):
                raise RuntimeError("Incomplete model download")
            temp.close()
            try:
                os.link(staging, path)
            except FileExistsError:
                pass
        finally:
            temp.close()
            staging.unlink()


def remove(conn, model_id):
    settings = get_settings()
    with model_lock:
        if settings.models_shared_readonly or model_id in active_models(conn):
            raise PermissionError("The model is active or the model folder is shared and read-only")
        paths = [p for p in model_paths(model_id) if p.exists() or p.is_symlink()]
        for path in paths:
            safety.assert_app_owned(path, settings.models_dir)
            safety.assert_app_owned(path.resolve(), settings.models_dir)
            for item in path.rglob("*") if path.is_dir() else ():
                safety.assert_app_owned(item, settings.models_dir)
                safety.assert_app_owned(item.resolve(), settings.models_dir)
        size = model_size(paths)
        manager().unload(model_id)
        for path in paths:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)
        return {"removed": bool(paths), "freed_bytes": size}
