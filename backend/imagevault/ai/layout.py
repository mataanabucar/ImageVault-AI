"""Layout evidence (v0.4.0 calibration review). Lead-owned.

A multi-photo layout (collage / grid) has straight panel seams that run the full height or width of the image.
``panel_seam`` measures, on the app-owned thumbnail (never the source file), the largest fraction of rows
(columns) that show a sharp step at the same column (row) in the central 70 % of the image. Collages score close
to 1; single photographs rarely exceed ~0.6 (a door frame or a backdrop edge can).

Stored per content in ``layout_evidence`` and reused until the thumbnail changes (``thumb_path``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..db.database import transaction, utcnow

VERSION = 1
STEP = 18.0            # grey-level step between neighbouring pixels counted as an edge
MARGIN = 0.15          # ignore seams in the outer 15 % (borders, frames)


def panel_seam(path: Path) -> float:
    from PIL import Image
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), np.float32)
    best = 0.0
    for a in (arr, arr.T):
        w = a.shape[1]
        lo, hi = int(w * MARGIN), int(w * (1 - MARGIN))
        if hi - lo < 2 or a.shape[0] < 8:
            continue
        d = np.abs(np.diff(a, axis=1))[:, lo:hi]
        best = max(best, float((d > STEP).mean(axis=0).max()))
    return round(best, 4)


def ensure(conn, data_dir: Path, ids: list[int] | None = None) -> int:
    """Compute missing / outdated layout evidence from thumbnails. Returns the number computed."""
    sel = "" if ids is None else " AND c.id IN (SELECT value FROM json_each(?))"
    import json
    args = () if ids is None else (json.dumps([int(i) for i in ids]),)
    rows = conn.execute(f"""SELECT c.id, c.thumb_path FROM contents c LEFT JOIN layout_evidence l ON l.content_id=c.id
                            WHERE c.thumb_path IS NOT NULL AND (l.content_id IS NULL OR l.version<>{VERSION}
                                  OR l.thumb_path IS NOT c.thumb_path){sel}""", args).fetchall()
    out = []
    root = Path(data_dir).resolve()
    for cid, tp in rows:
        p = (root / tp).resolve()
        if root not in p.parents or not p.is_file():
            continue
        try:
            out.append((cid, panel_seam(p), VERSION, tp, utcnow()))
        except Exception:                                  # unreadable thumbnail: no evidence, no change
            continue
    for i in range(0, len(out), 500):
        with transaction(conn):
            conn.executemany("""INSERT INTO layout_evidence(content_id,panel_seam,version,thumb_path,updated_at)
                                VALUES (?,?,?,?,?) ON CONFLICT(content_id) DO UPDATE SET panel_seam=excluded.panel_seam,
                                version=excluded.version, thumb_path=excluded.thumb_path, updated_at=excluded.updated_at""",
                             out[i:i + 500])
    return len(out)


def seams(conn, ids: list[int]) -> dict[int, float]:
    import json
    return {r[0]: r[1] for r in conn.execute(
        f"SELECT content_id, panel_seam FROM layout_evidence WHERE version={VERSION} "
        "AND content_id IN (SELECT value FROM json_each(?))", (json.dumps([int(i) for i in ids]),))}
