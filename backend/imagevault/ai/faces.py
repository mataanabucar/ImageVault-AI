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
import heapq
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from .. import perf
from ..config import get_settings
from ..db.database import transaction, utcnow
from .model_store import FACES
from .models import manager, model_session

CLUSTER_THRESHOLD = 0.42
MIN_FACE_PX = 20
DEFAULT_MAX_SIDE = 1024
MATCH_MARGIN = 0.06


def _model_paths() -> tuple[Path, Path]:
    d = get_settings().models_dir / "faces"
    det = next((p for p in (d / "face_detection_yunet_2026may.onnx", d / "face_detection_yunet_2023mar.onnx") if p.exists()), None)
    rec = d / "face_recognition_sface_2021dec.onnx"
    if det is None or not rec.exists():
        raise FileNotFoundError(f"Face models missing in {d} (run scripts/install.ps1)")
    return det, rec


def _models():
    import cv2

    def load(_device, _fp16):
        det, rec = _model_paths()
        return (cv2.FaceDetectorYN.create(str(det), "", (320, 320), 0.8, 0.3, 50),
                cv2.FaceRecognizerSF.create(str(rec), ""))

    return manager().get(FACES, load)


@model_session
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


def _iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / max(area - overlap, 1e-8)


def multiscale_faces(image, people_count):
    detections = [(*d, 1.0) for d in detect_faces(image)]
    w, h = image.size
    if get_settings().prefs.face_multiscale and (
        len(detections) < (people_count or 1) or any(
            min((box[2] - box[0]) * w, (box[3] - box[1]) * h) < 48 for box, *_ in detections
        )
    ):
        # Four overlapping views retain faces that straddle a tile edge. A single upscale
        # is cheaper for small inputs.
        tile_boxes = [(0, 0, w, h)] if max(w, h) <= 512 else [
            (x, y, x + tw, y + th)
            for tw, th in [(max(1, w * 3 // 5), max(1, h * 3 // 5))]
            for x in (0, w - tw) for y in (0, h - th)
        ]
        for x, y, end_x, end_y in tile_boxes:
            tile = image.crop((x, y, end_x, end_y))
            tw, th = tile.size
            zoom = min(2.0, 1024 / max(tw, th))
            tile = tile.resize((max(1, round(zoom * tw)), max(1, round(zoom * th))), Image.Resampling.LANCZOS)
            for (left, top, right, bottom), score, embedding in detect_faces(tile):
                box = [(x + left * tw) / w, (y + top * th) / h, (x + right * tw) / w, (y + bottom * th) / h]
                detections.append((box, score, embedding, zoom))
    kept = []
    for result in sorted(detections, key=lambda d: (d[2] is not None, d[1], d[3]), reverse=True):
        if all(_iou(result[0], other[0]) < 0.4 for other in kept):
            kept.append(result)
    return kept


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
    from .service import _thumb
    return _thumb(st.data_dir, row["thumb_path"])


def _centroid(conn, cid, before=None):
    rows = conn.execute(
        """SELECT f.embedding FROM faces f JOIN face_clusters p ON p.id=f.cluster_id
           WHERE f.cluster_id=? AND f.ignored=0 AND f.embedding IS NOT NULL
             AND (? IS NULL OR f.id<? OR f.user_assigned=1 OR p.name IS NOT NULL)
           ORDER BY f.user_assigned DESC,f.score DESC,f.id LIMIT 200""", (cid, before, before)
    ).fetchall()
    if rows:
        mean = np.stack([np.frombuffer(r[0], np.float32) for r in rows]).mean(axis=0)
        return mean / max(np.linalg.norm(mean), 1e-8)
    return None


def _shortlist(conn, vectors, before=None):
    """Compare a bounded face batch against streamed cluster centroids."""
    if not vectors:
        return []
    matrix = np.stack(vectors)
    results = [[] for _ in vectors]
    for (cid,) in conn.execute("SELECT id FROM face_clusters ORDER BY id"):
        centroid = _centroid(conn, cid, before)
        if centroid is None:
            continue
        for i in np.flatnonzero((scores := matrix @ centroid) >= CLUSTER_THRESHOLD):
            result = results[i]
            item = (float(scores[i]), cid)
            if len(result) < 8:
                heapq.heappush(result, item)
            else:
                heapq.heappushpop(result, item)
    return results


def _pick_cluster(conn, content_id, scores, fresh, embedding, before=None):
    eligible = {cid: score for score, cid in scores}
    for cid, vector in fresh.items():
        similarity = float(vector @ embedding)
        if similarity >= CLUSTER_THRESHOLD:
            eligible[cid] = max(similarity, eligible.get(cid, 0))
    ranked = [
        (score, cid) for cid, score in eligible.items()
        if not conn.execute(
            """SELECT 1 FROM faces f JOIN face_clusters p ON p.id=f.cluster_id
               WHERE f.content_id=? AND f.cluster_id=? AND f.ignored=0
                 AND (? IS NULL OR f.id<? OR f.user_assigned=1 OR p.name IS NOT NULL) LIMIT 1""",
            (content_id, cid, before, before),
        ).fetchone()
    ]
    best = heapq.nlargest(2, ranked)
    if best and (len(best) == 1 or best[0][0] - best[1][0] >= MATCH_MARGIN):
        return best[0][1]
    return None


def _create_cluster(conn):
    return conn.execute("INSERT INTO face_clusters(name,face_count,created_at) VALUES (NULL,0,?)", (utcnow(),)).lastrowid


def process_contents(conn: sqlite3.Connection, rows: list[sqlite3.Row], *, ctx=None) -> int:
    """Detect and regroup faces while preserving review decisions and named faces."""
    st = get_settings()
    detected = []
    for row in rows:
        if ctx:
            ctx.check()
        try:
            with perf.stage("faces.load_input"):
                image = _face_input(conn, row, st)
            if image is None:
                continue
            count = conn.execute("SELECT people_count FROM contents WHERE id=?", (row["id"],)).fetchone()[0]
            with perf.stage("faces.detect_embed"):
                detected.append((row["id"], multiscale_faces(image, count)))
        except Exception as exc:
            if ctx:
                ctx.error(None, "faces", f"Content {row['id']}: {exc}")
    with transaction(conn):
        pending = []
        for cid, detections in detected:
            conn.execute("""DELETE FROM faces WHERE content_id=? AND user_assigned=0 AND ignored=0
                            AND (cluster_id IS NULL OR cluster_id IN (SELECT id FROM face_clusters WHERE name IS NULL))""",
                         (cid,))
            kept = [json.loads(r[0]) for r in conn.execute("SELECT bbox_json FROM faces WHERE content_id=?", (cid,))]
            pending.extend((cid, box, score, emb, scale) for box, score, emb, scale in detections
                           if all(_iou(box, previous) < 0.4 for previous in kept))
        scores = iter(_shortlist(conn, [emb for _, _, _, emb, _ in pending if emb is not None]))
        fresh = {}
        for cid, box, score, embedding, scale in pending:
            cluster = None
            if embedding is not None:
                cluster = _pick_cluster(conn, cid, next(scores), fresh, embedding)
                if cluster is None:
                    cluster = _create_cluster(conn)
                    fresh[cluster] = embedding
            conn.execute("INSERT INTO faces(content_id,bbox_json,score,embedding,cluster_id,det_scale) VALUES (?,?,?,?,?,?)",
                         (cid, json.dumps(box), score, embedding.tobytes() if embedding is not None else None, cluster, scale))
        for cid, _ in detected:
            refresh_face_count(conn, cid)
        refresh_cluster_counts(conn)
    return len(pending)


def refresh_face_count(conn, cid):
    conn.execute("UPDATE contents SET face_count=(SELECT count(*) FROM faces WHERE content_id=? AND ignored=0) WHERE id=?",
                 (cid, cid))


def refresh_cluster_counts(conn: sqlite3.Connection) -> None:
    conn.execute("""UPDATE face_clusters SET face_count=(SELECT COUNT(*) FROM faces f
                    WHERE f.cluster_id=face_clusters.id AND f.ignored=0)""")
    conn.execute("""DELETE FROM face_clusters WHERE face_count=0 AND name IS NULL
                    AND NOT EXISTS (SELECT 1 FROM faces WHERE cluster_id=face_clusters.id)""")
    conn.execute("""UPDATE face_clusters SET cover_face_id=(
                    SELECT id FROM faces f WHERE f.cluster_id=face_clusters.id AND f.ignored=0
                    ORDER BY f.user_assigned DESC,f.score DESC,f.id LIMIT 1)
                    WHERE cover_face_id IS NULL OR NOT EXISTS (
                        SELECT 1 FROM faces f WHERE f.id=face_clusters.cover_face_id
                        AND f.cluster_id=face_clusters.id AND f.ignored=0)""")


def recluster(conn, ctx):
    candidates = """FROM faces f LEFT JOIN face_clusters p ON p.id=f.cluster_id
                    WHERE f.ignored=0 AND f.user_assigned=0 AND f.embedding IS NOT NULL AND p.name IS NULL"""
    total = conn.execute(f"SELECT count(*) {candidates}").fetchone()[0]
    last = done = 0
    ctx.progress(0, total, stage="faces_recluster")
    while True:
        ctx.check()
        with transaction(conn):
            rows = conn.execute(f"SELECT f.* {candidates} AND f.id>? ORDER BY f.id LIMIT 64", (last,)).fetchall()
            if not rows:
                return
            vectors = [np.frombuffer(r["embedding"], np.float32) for r in rows]
            shortlists = _shortlist(conn, vectors, before=rows[0]["id"])
            fresh = {}
            for row, vector, shortlist in zip(rows, vectors, shortlists):
                target = _pick_cluster(conn, row["content_id"], shortlist, fresh, vector, before=row["id"])
                if target is None:
                    old = row["cluster_id"]
                    occupied = old is not None and conn.execute(
                        "SELECT 1 FROM faces WHERE cluster_id=? AND (id<? OR user_assigned=1) LIMIT 1",
                        (old, row["id"]),
                    ).fetchone()
                    target = old if old is not None and not occupied else _create_cluster(conn)
                fresh.setdefault(target, vector)
                conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (target, row["id"]))
            refresh_cluster_counts(conn)
        last = rows[-1]["id"]
        done += len(rows)
        ctx.progress(done, total, stage="faces_recluster")


def suggestions(conn, cid, limit):
    centroid = _centroid(conn, cid)
    if centroid is None:
        return []
    rows = conn.execute(
        """SELECT f.* FROM faces f LEFT JOIN face_clusters p ON p.id=f.cluster_id
           WHERE f.ignored=0 AND f.user_assigned=0 AND f.embedding IS NOT NULL AND p.name IS NULL
               AND f.cluster_id IS NOT ? AND NOT EXISTS (
                   SELECT 1 FROM faces same WHERE same.cluster_id=? AND same.content_id=f.content_id AND same.ignored=0)""",
        (cid, cid),
    )

    def ranked():
        for row in rows:
            similarity = float(centroid @ np.frombuffer(row["embedding"], np.float32))
            if similarity >= CLUSTER_THRESHOLD:
                yield row, similarity

    return heapq.nlargest(limit, ranked(), key=lambda hit: (hit[1], -hit[0]["id"]))
