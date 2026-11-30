"""Optional local face grouping (lead-owned): YuNet detection + SFace embeddings (OpenCV Zoo,
MIT / Apache-2.0). Online centroid clustering with a conservative threshold (stricter than SFace's
0.363 match threshold) to avoid merging different people.

Detection input (v0.2.0): images that contain people are decoded read-only from the source at up to
``prefs.face_detection_max_side`` pixels (JPEG DCT draft scaling keeps this cheap), falling back to the
SSD thumbnail. On COCO val2017 people images, 640 px input raised visible-face recall from 0.515 to
0.688 (small faces 0.335 -> 0.565) versus 384 px thumbnails (tools/eval_ai.py faces).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from .. import perf
from ..config import get_settings
from ..db.database import transaction, utcnow

CLUSTER_THRESHOLD = 0.42
MIN_FACE_PX = 20
DEFAULT_MAX_SIDE = 1024
_local = threading.local()


def _model_paths() -> tuple[Path, Path]:
    d = get_settings().models_dir / "faces"
    det = next((p for p in (d / "face_detection_yunet_2026may.onnx", d / "face_detection_yunet_2023mar.onnx") if p.exists()), None)
    rec = d / "face_recognition_sface_2021dec.onnx"
    if det is None or not rec.exists():
        raise FileNotFoundError(f"Face models missing in {d} (run scripts/install.ps1)")
    return det, rec


def _models():
    import cv2
    if not hasattr(_local, "det"):
        det, rec = _model_paths()
        _local.det = cv2.FaceDetectorYN.create(str(det), "", (320, 320), 0.8, 0.3, 50)
        _local.rec = cv2.FaceRecognizerSF.create(str(rec), "")
    return _local.det, _local.rec


def detect_faces(img: Image.Image) -> list[tuple[list[float], float, np.ndarray | None]]:
    """Return [(normalized bbox, score, 128-d L2-normalized embedding or None)]."""
    det, rec = _models()
    bgr = np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    out = []
    if faces is None:
        return out
    for f in faces:
        x, y, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])
        bbox = [max(0, x / w), max(0, y / h), min(1, (x + fw) / w), min(1, (y + fh) / h)]
        emb = None
        if min(fw, fh) >= MIN_FACE_PX:
            crop = rec.alignCrop(bgr, f)
            v = rec.feature(crop).reshape(-1).astype(np.float32)
            emb = v / max(np.linalg.norm(v), 1e-8)
        out.append((bbox, score, emb))
    return out


def _source_image(conn: sqlite3.Connection, content_id: int, max_side: int, st) -> Image.Image | None:
    """Decode the content's source file read-only at no more than max_side pixels (JPEG draft scaling).
    The opened handle must still be the indexed file version (final path, size, mtime) outside every
    forbidden root; otherwise the thumbnail is used."""
    import os
    import stat as stat_mod
    from PIL import ImageOps
    from .. import safety
    from ..scanner.discovery import forbidden, forbidden_roots
    roots = forbidden_roots(conn, st.data_dir)
    for row in conn.execute("""SELECT f.path,f.size,f.mtime_ns,s.path AS source_root FROM files f
                               JOIN sources s ON s.id=f.source_id
                               WHERE f.content_id=? AND f.status NOT IN ('missing','error')
                               ORDER BY f.excluded, f.origin_score DESC, f.id LIMIT 4""", (content_id,)):
        path = row["path"]
        if forbidden(path, roots):
            continue
        try:
            with safety.open_source_readonly(path) as stream:
                info = os.fstat(stream.fileno())
                final = safety.file_final_path(stream)
                if (not stat_mod.S_ISREG(info.st_mode) or (info.st_size, info.st_mtime_ns) != (row["size"], row["mtime_ns"])
                        or final != Path(path) or forbidden(str(final), roots)
                        or not safety.is_within(final, Path(row["source_root"]).absolute())):
                    continue
                with Image.open(stream) as im:
                    if im.width * im.height > st.prefs.max_decode_pixels:
                        continue
                    if im.format == "JPEG":
                        im.draft("RGB", (max_side, max_side))
                    im.load()
                    im = ImageOps.exif_transpose(im).convert("RGB")
                after = os.fstat(stream.fileno())
                if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                    continue
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                return im
        except Exception:
            continue
    return None


def _face_input(conn: sqlite3.Connection, row, st) -> Image.Image | None:
    max_side = int(getattr(st.prefs, "face_detection_max_side", DEFAULT_MAX_SIDE) or 0)
    if max_side > st.prefs.thumbnail_size:
        image = _source_image(conn, row["id"], max_side, st)
        if image is not None:
            return image
    if not row["thumb_path"]:
        return None
    with Image.open(st.data_dir / row["thumb_path"]) as im:
        return im.convert("RGB")


def _centroids(conn: sqlite3.Connection) -> tuple[list[int], np.ndarray]:
    ids, vecs = [], []
    for (cid,) in conn.execute("SELECT id FROM face_clusters"):
        rows = conn.execute("SELECT embedding FROM faces WHERE cluster_id=? AND embedding IS NOT NULL LIMIT 200", (cid,)).fetchall()
        if not rows:
            continue
        m = np.stack([np.frombuffer(r[0], np.float32) for r in rows]).mean(0)
        ids.append(cid); vecs.append(m / max(np.linalg.norm(m), 1e-8))
    return ids, (np.stack(vecs) if vecs else np.zeros((0, 128), np.float32))


def process_contents(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> int:
    """Detect faces for given contents (id, thumb_path), store, and assign clusters."""
    st = get_settings()
    ids, cents = _centroids(conn)
    n = 0
    now = utcnow()
    detected = []
    # Read and detect outside the write transaction (source reads can be slow on HDDs).
    for r in rows:
        try:
            with perf.stage("faces.load_input"):
                im = _face_input(conn, r, st)
            if im is None:
                continue
            with perf.stage("faces.detect_embed"):
                detected.append((r, detect_faces(im)))
        except Exception:
            continue
    with transaction(conn):
        for r, faces in detected:
            conn.execute("DELETE FROM faces WHERE content_id=? AND user_assigned=0", (r["id"],))
            for bbox, score, emb in faces:
                cluster = None
                if emb is not None:
                    if len(ids):
                        sims = cents @ emb
                        k = int(np.argmax(sims))
                        if sims[k] >= CLUSTER_THRESHOLD:
                            cluster = ids[k]
                    if cluster is None:
                        cluster = conn.execute("INSERT INTO face_clusters(name, face_count, created_at) VALUES (NULL,0,?)",
                                               (now,)).lastrowid
                        ids.append(cluster)
                        cents = np.vstack([cents, emb[None]])
                fid = conn.execute("INSERT INTO faces(content_id, bbox_json, score, embedding, cluster_id) VALUES (?,?,?,?,?)",
                                   (r["id"], json.dumps(bbox), score, emb.tobytes() if emb is not None else None, cluster)).lastrowid
                if cluster is not None:
                    conn.execute("UPDATE face_clusters SET cover_face_id=COALESCE(cover_face_id, ?) WHERE id=?", (fid, cluster))
                n += 1
            conn.execute("UPDATE contents SET face_count=? WHERE id=?", (len(faces), r["id"]))
        refresh_cluster_counts(conn)
    return n


def refresh_cluster_counts(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE face_clusters SET face_count=(SELECT COUNT(*) FROM faces f WHERE f.cluster_id=face_clusters.id)")
    conn.execute("DELETE FROM face_clusters WHERE face_count=0 AND name IS NULL")
    conn.execute("UPDATE face_clusters SET cover_face_id=(SELECT MIN(id) FROM faces f WHERE f.cluster_id=face_clusters.id) "
                 "WHERE cover_face_id IS NULL OR cover_face_id NOT IN (SELECT id FROM faces)")
