"""Stage candidate pairs and complete-link groups before atomic publication."""
from __future__ import annotations

import json
from collections import defaultdict

from ..db.database import transaction, utcnow
from ..quality.recommend import file_preference, recommend
from ..quality.context import content_context
from .candidates import HashIndex, embedding_proposals, signatures
from .relations import (DUPLICATE_RELATIONS, LOCAL_VERIFICATION_VERSION, Relation,
                        ThumbnailVerifier, distance, local_pixel_verifier)

ALGO_VERSION = LOCAL_VERIFICATION_VERSION
_GROUP_LIMIT = 64
_ELIGIBLE_FILE = "f.excluded=0 AND f.status NOT IN ('missing','error')"


def _stage_contents(conn):
    # Indexes, provisional pairs and component membership can spill to disk.
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    conn.execute("DROP TABLE IF EXISTS ws_b_contents")
    conn.execute(f"""
        CREATE TEMP TABLE ws_b_contents AS
        SELECT c.* FROM contents c
        WHERE c.decode_status='ok' AND c.width>0 AND c.height>0
        AND EXISTS(SELECT 1 FROM files f WHERE f.content_id=c.id AND {_ELIGIBLE_FILE})
    """)
    conn.execute("CREATE UNIQUE INDEX ws_b_content_id ON ws_b_contents(id)")
    conn.execute("CREATE INDEX ws_b_capture ON ws_b_contents(format, capture_time, camera_model)")
    conn.execute("DROP TABLE IF EXISTS ws_b_pairs")
    conn.execute("""
        CREATE TEMP TABLE ws_b_pairs (
          a_id INTEGER, b_id INTEGER, phash_dist INTEGER, pdq_dist INTEGER,
          ssim REAL, relation TEXT, confidence REAL, details_json TEXT,
          PRIMARY KEY (a_id,b_id)
        ) WITHOUT ROWID
    """)
    conn.execute("CREATE INDEX ws_b_pair_order ON ws_b_pairs(relation, confidence DESC, a_id, b_id)")


def content_files(conn, content_id, limit=16):
    """Eligible indexed files of a content with their source roots (for directory context)."""
    return [dict(r) for r in conn.execute(
        """SELECT f.id, f.path, s.path AS source_root FROM files f JOIN sources s ON s.id=f.source_id
           WHERE f.content_id=? AND f.excluded=0 AND f.status NOT IN ('missing','error')
           ORDER BY f.id LIMIT ?""", (content_id, limit))]


def _content(conn, key):
    return conn.execute("SELECT * FROM ws_b_contents WHERE id=?", (key,)).fetchone()


def _pair(conn, a, b):
    return conn.execute("SELECT * FROM ws_b_pairs WHERE a_id=? AND b_id=?", sorted((a,b))).fetchone()


def _verify_pairs(conn, ctx, settings):
    index = HashIndex(conn, settings.prefs)
    verifier = ThumbnailVerifier(settings.data_dir, ctx.error)
    compare_pixels = local_pixel_verifier(conn, settings, ctx.error, ctx.check)

    def verify(a, b):
        result = verifier.verify(a, b)
        if result is None:
            return
        relation, confidence, ssim, details = result
        if relation in DUPLICATE_RELATIONS:
            tile_delta = compare_pixels(a, b, upscaled=relation == Relation.UPSCALED or
                                        max(a["upscale_score"] or 0, b["upscale_score"] or 0) >= 0.48)
            details["max_tile_mae"] = tile_delta[0] if tile_delta else None
            if tile_delta is None:
                relation, confidence = Relation.SIMILAR, 0.80
            elif tile_delta[0] > tile_delta[1]:
                same_second = a["capture_time"] and a["capture_time"] == b["capture_time"]
                relation, confidence = (Relation.SIMILAR if same_second else Relation.EDITED), 0.86
        pa, da = signatures(a)
        pb, db = signatures(b)
        conn.execute("INSERT OR IGNORE INTO ws_b_pairs VALUES (?,?,?,?,?,?,?,?)",
                     (a["id"], b["id"], distance(pa, pb), distance(da, db),
                      ssim, relation, confidence, json.dumps(details)))

    total = conn.execute("SELECT count(*) FROM ws_b_contents").fetchone()[0]
    ctx.progress(done=0, total=total, stage="verify")
    last = 0
    done = 0
    while True:
        rows = conn.execute("SELECT * FROM ws_b_contents WHERE id>? ORDER BY id LIMIT 32", (last,)).fetchall()
        if not rows:
            break
        # Deferred BEGIN lets this batch update temp tables while the job
        # context records errors independently in the main database.
        conn.execute("BEGIN")
        with conn:
            for b in rows:
                ctx.check()
                last = b["id"]
                thumb = verifier.thumbnail(b["thumb_path"])
                proposals = {}
                for key, crop in index.proposals(b, thumb[1] if thumb is not None else None):
                    proposals[key] = crop or proposals.get(key, False)
                if b["format"] in {"raw", "jpeg"} and b["capture_time"] and b["camera_model"]:
                    for (key,) in conn.execute("""
                        SELECT id FROM ws_b_contents WHERE format=? AND capture_time=? AND camera_model=?
                        AND id<? ORDER BY id DESC LIMIT 64
                    """, ("jpeg" if b["format"] == "raw" else "raw", b["capture_time"], b["camera_model"], last)):
                        proposals[key] = True
                for key, extra in proposals.items():
                    ctx.check()
                    a = _content(conn, key)
                    if extra or index.within_radius(a, b):
                        verify(a, b)
                done += 1
        ctx.progress(done=done, stage="verify")
        ctx.checkpoint({"stage": "verify", "through_content_id": last, "restart_stage": True})

    budget = int(max(1, settings.limits.ram_budget_gb) * 1024 ** 3 * 0.04)
    for a, b in embedding_proposals(conn, ctx, budget):
        ctx.check()
        if _pair(conn, a, b) is None:
            verify(_content(conn, a), _content(conn, b))
    return verify


def _clusters(conn, ctx):
    """Greedy complete linkage on verified equivalence edges, strongest first."""
    conn.execute("DROP TABLE IF EXISTS ws_b_clusters")
    conn.execute("CREATE TEMP TABLE ws_b_clusters(id INTEGER PRIMARY KEY, root INTEGER NOT NULL)")
    conn.execute("CREATE INDEX ws_b_root ON ws_b_clusters(root,id)")
    relations = tuple(sorted(DUPLICATE_RELATIONS))
    marks = ",".join("?" for _ in relations)
    edges = conn.execute(f"""
        SELECT a_id,b_id FROM ws_b_pairs WHERE relation IN ({marks}) AND confidence>=0.9
        ORDER BY confidence DESC,a_id,b_id
    """, relations)
    for a, b in edges:
        ctx.check()
        sides = []
        for key in (a, b):
            root = conn.execute("SELECT root FROM ws_b_clusters WHERE id=?", (key,)).fetchone()
            if root is None:
                sides.append((key, [key]))
            else:
                members = conn.execute("SELECT id FROM ws_b_clusters WHERE root=?", root)
                sides.append((root[0], [m[0] for m in members]))
        (left, aa), (right, bb) = sides
        if left == right or len(aa) + len(bb) > _GROUP_LIMIT:
            continue
        for x in aa:
            for y in bb:
                link = _pair(conn, x, y)
                if link is None or link["relation"] not in DUPLICATE_RELATIONS or link["confidence"] < 0.9:
                    break
            else:
                continue
            break
        else:
            root = min(left, right)
            conn.executemany("INSERT OR REPLACE INTO ws_b_clusters VALUES (?,?)",
                             ((key, root) for key in aa + bb))


def _recommend_group(conn, members, variants=()):
    upscaled = set()
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            pair = _pair(conn, a, b)
            if pair and pair["relation"] == Relation.UPSCALED:
                upscaled.add(json.loads(pair["details_json"])["upscaled_id"])
    rows = [_content(conn, key) for key in members]
    context = {row["id"]: content_context(content_files(conn, row["id"]), row["format"]) for row in rows}
    return recommend(rows, preserve=variants, upscaled=upscaled, context=context)


def _stage_group(conn, kind, anchor, winner, confidence, status, recommendation, members, file_id=None):
    # Signature is stable even when the highest-ranked member changes.
    signature = json.dumps(sorted(key for key, *_ in members))
    group = conn.execute("""
        INSERT OR IGNORE INTO ws_b_groups
        (kind, signature, status, confidence, anchor, winner, file_id, recommendation)
        VALUES (?,?,?,?,?,?,?,?)
    """, (kind, signature, status, confidence, anchor, winner, file_id, json.dumps(recommendation)))
    if group.rowcount:
        conn.executemany("INSERT INTO ws_b_members VALUES (?,?,?,?,?)",
                         ((group.lastrowid, *member) for member in members))


def _make_groups(conn, ctx, verify):
    conn.execute("DROP TABLE IF EXISTS ws_b_groups")
    conn.execute("DROP TABLE IF EXISTS ws_b_members")
    conn.execute("""CREATE TEMP TABLE ws_b_groups (
        id INTEGER PRIMARY KEY, kind TEXT, signature TEXT, status TEXT, confidence REAL, anchor INTEGER,
        winner INTEGER, file_id INTEGER, recommendation TEXT, UNIQUE(kind,signature))""")
    conn.execute("""CREATE TEMP TABLE ws_b_members (
        group_id INTEGER, content_id INTEGER, relation TEXT, similarity REAL, role TEXT,
        PRIMARY KEY(group_id,content_id)) WITHOUT ROWID""")
    # A variant gets one review relationship. If it contradicts a primary member
    # or if coverage is incomplete, use a separate variant-only review group.
    conn.execute("DROP TABLE IF EXISTS ws_b_variants")
    conn.execute("CREATE TEMP TABLE ws_b_variants(id INTEGER PRIMARY KEY, anchor INTEGER, root INTEGER)")
    conn.execute("CREATE INDEX ws_b_variant_root ON ws_b_variants(root)")
    for pair in conn.execute("""
        SELECT * FROM ws_b_pairs WHERE relation IN ('cropped','edited','similar')
        AND confidence>=0.8 ORDER BY confidence DESC,a_id,b_id
    """):
        ctx.check()
        a, b = pair["a_id"], pair["b_id"]
        roots = {row["id"]: row["root"] for row in conn.execute(
            "SELECT id,root FROM ws_b_clusters WHERE id IN (?,?)", (a,b))}
        is_raw_pair = json.loads(pair["details_json"]).get("raw_jpeg")
        if is_raw_pair:
            anchor = a if _content(conn, a)["format"] == "raw" else b
        elif len(roots) == 1:
            anchor = next(iter(roots))
        elif pair["relation"] == Relation.CROPPED:
            anchor = max((a, b), key=lambda key: (_content(conn, key)["width"] * _content(conn, key)["height"], -key))
        else:
            anchor, _, _ = _recommend_group(conn, [a, b])
        variant = b if a == anchor else a
        if variant in roots and len(roots) == 1 and not is_raw_pair:
            continue
        conn.execute("INSERT OR IGNORE INTO ws_b_variants VALUES (?,?,?)", (variant, anchor, roots.get(anchor)))

    ctx.progress(stage="groups")
    for (root,) in conn.execute("SELECT DISTINCT root FROM ws_b_clusters ORDER BY root"):
        ctx.check()
        members = [r[0] for r in conn.execute("SELECT id FROM ws_b_clusters WHERE root=?", (root,))]
        winner, keeps, rec = _recommend_group(conn, members)
        visual = [(winner, "anchor", 1.0, "keep")]
        confidence = 1.0
        for key in members:
            if key != winner:
                link = _pair(conn, winner, key)
                confidence = min(confidence, link["confidence"])
                visual.append((key, link["relation"], link["ssim"], "keep" if key in keeps else "duplicate"))
        for variant, _, _ in conn.execute(
                "SELECT * FROM ws_b_variants WHERE root=? ORDER BY id LIMIT ?", (root, _GROUP_LIMIT)):
            ctx.check()
            if variant in members or len(visual) >= _GROUP_LIMIT:
                continue
            for key, *_ in visual:
                ctx.check()
                link = _pair(conn, variant, key)
                if link is None:
                    lo, hi = sorted((variant, key))
                    verify(_content(conn, lo), _content(conn, hi))
                    link = _pair(conn, variant, key)
                if link is None or link["relation"] not in {Relation.CROPPED, Relation.EDITED}:
                    break
            else:
                link = _pair(conn, variant, winner)
                visual.append((variant, link["relation"], link["ssim"], "variant"))
                conn.execute("UPDATE ws_b_variants SET root=-1 WHERE id=?", (variant,))
        _stage_group(conn, "visual", winner, winner, confidence,
                     "confirmed" if rec["confident"] else "uncertain", rec, visual)

    for variant, anchor, root in conn.execute("SELECT * FROM ws_b_variants WHERE root IS NULL OR root<>-1"):
        ctx.check()
        pair = _pair(conn, anchor, variant)
        rec = {"reasons": ["Retain both versions for review"], "confident": False, "scores": {}}
        _stage_group(conn, "visual", anchor, anchor, pair["confidence"], "uncertain", rec,
                     [(anchor, "anchor", 1.0, "keep"), (variant, pair["relation"], pair["ssim"], "variant")])

    for (key,) in conn.execute(f"""
        SELECT f.content_id FROM files f WHERE f.content_id IS NOT NULL AND {_ELIGIBLE_FILE}
        GROUP BY f.content_id HAVING count(*)>=2
    """):
        ctx.check()
        file_id = conn.execute(f"""SELECT f.id FROM files f WHERE f.content_id=? AND {_ELIGIBLE_FILE}
            ORDER BY {file_preference()} LIMIT 1""", (key,)).fetchone()[0]
        rec = {"reasons": ["Byte-identical copies. Preferred user origin, path and earliest modification time."],
               "confident": True}
        _stage_group(conn, "exact", key, key, 1.0, "confirmed", rec, [(key, "exact", 1.0, "keep")], file_id)


def _publish(conn):
    stamp = utcnow()
    with transaction(conn):
        conn.execute("DELETE FROM dup_pairs")
        conn.execute("""INSERT INTO dup_pairs SELECT p.*,?,? FROM ws_b_pairs p
                     JOIN contents a ON a.id=p.a_id JOIN contents b ON b.id=p.b_id""", (ALGO_VERSION, stamp))
        conn.execute("DROP TABLE IF EXISTS ws_b_previous")
        conn.execute("""CREATE TEMP TABLE ws_b_previous AS SELECT g.id,g.kind,
            '[' || (SELECT group_concat(content_id, ', ') FROM (
                SELECT content_id FROM dup_members WHERE group_id=g.id ORDER BY content_id)) || ']' AS signature
            FROM dup_groups g""")
        conn.execute("CREATE INDEX ws_b_previous_signature ON ws_b_previous(kind,signature)")
        # Keep reviewed/dismissed memberships and overrides if new matches are found.
        # Overlapping groups remain conservative because explicit keeps take precedence.
        for g in conn.execute("SELECT * FROM ws_b_groups ORDER BY id"):
            missing = conn.execute("""
                SELECT 1 FROM ws_b_members m LEFT JOIN contents c ON c.id=m.content_id
                WHERE m.group_id=? AND c.id IS NULL LIMIT 1
            """, (g["id"],)).fetchone()
            if missing:
                continue
            old = conn.execute("""
                SELECT p.id,g.status FROM ws_b_previous p JOIN dup_groups g ON g.id=p.id
                WHERE p.kind=? AND p.signature=? ORDER BY p.id LIMIT 1
            """, (g["kind"], g["signature"])).fetchone()
            file_id = g["file_id"]
            if file_id and not conn.execute("SELECT 1 FROM files WHERE id=?", (file_id,)).fetchone():
                file_id = None
            if old:
                group_id = old["id"]
                conn.execute("DELETE FROM ws_b_previous WHERE id=?", (group_id,))
                if old["status"] in {"reviewed", "dismissed"}:
                    continue
                conn.execute("""
                    UPDATE dup_groups SET status=?,confidence=?,anchor_content_id=?,recommended_content_id=?,
                    recommended_file_id=?,recommendation_json=?,algo_version=? WHERE id=?
                """, (g["status"], g["confidence"], g["anchor"], g["winner"], file_id,
                      g["recommendation"], ALGO_VERSION, group_id))
                conn.execute("DELETE FROM dup_members WHERE group_id=?", (group_id,))
            else:
                group_id = conn.execute("""
                    INSERT INTO dup_groups(kind,status,confidence,anchor_content_id,recommended_content_id,
                    recommended_file_id,recommendation_json,algo_version,created_at) VALUES(?,?,?,?,?,?,?,?,?)
                """, (g["kind"], g["status"], g["confidence"], g["anchor"], g["winner"], file_id,
                      g["recommendation"], ALGO_VERSION, stamp)).lastrowid
            conn.execute("""INSERT INTO dup_members SELECT ?,content_id,relation,similarity,role
                         FROM ws_b_members WHERE group_id=?""", (group_id, g["id"]))
        conn.execute("""DELETE FROM dup_groups WHERE status NOT IN ('reviewed','dismissed')
                     AND id IN (SELECT id FROM ws_b_previous)""")


def _backfill_blockiness(conn, ctx, settings):
    """Contents analyzed before the JPEG-history metric existed lack details.blockiness. Compute it
    (read-only decode of the source) for lossless-format members of verified duplicate pairs, so a
    PNG converted from a JPEG is not mistaken for a clean archival master."""
    import os
    import stat as _stat
    from pathlib import Path

    import numpy as np

    from ..media.decode import decode_stream
    from ..quality.score import blockiness
    from ..safety import open_source_readonly
    relations = tuple(DUPLICATE_RELATIONS)
    marks = ",".join("?" * len(relations))
    rows = conn.execute(f"""
        SELECT DISTINCT c.id, c.quality_json FROM ws_b_contents c JOIN ws_b_pairs p ON c.id IN (p.a_id, p.b_id)
        WHERE p.relation IN ({marks}) AND c.format IN ('png','tiff','bmp','webp')
          AND json_extract(coalesce(c.quality_json,'{{}}'), '$.details.blockiness') IS NULL
    """, relations).fetchall()
    for row in rows:
        ctx.check()
        f = conn.execute(f"""SELECT f.path, f.size, f.mtime_ns FROM files f WHERE f.content_id=? AND {_ELIGIBLE_FILE}
                             ORDER BY f.id LIMIT 1""", (row["id"],)).fetchone()
        if f is None:
            continue
        try:
            with open_source_readonly(f["path"]) as handle:
                info = os.fstat(handle.fileno())
                if not _stat.S_ISREG(info.st_mode) or (info.st_size, info.st_mtime_ns) != (f["size"], f["mtime_ns"]):
                    continue
                decoded = decode_stream(handle, Path(f["path"]).suffix,
                                        max_pixels=min(settings.prefs.max_decode_pixels, 45_000_000))
            if decoded.analysis_scale < 0.999:
                continue
            value = blockiness(np.asarray(decoded.image.convert("L"), np.float32))
        except Exception as exc:  # decode problems never block dedup
            ctx.error(f["path"], "blockiness", str(exc))
            continue
        quality = json.loads(row["quality_json"] or "{}")
        quality.setdefault("details", {})["blockiness"] = value
        payload = json.dumps(quality)
        conn.execute("UPDATE contents SET quality_json=? WHERE id=?", (payload, row["id"]))
        conn.execute("UPDATE ws_b_contents SET quality_json=? WHERE id=?", (payload, row["id"]))


def run_dedup(conn, ctx, settings) -> dict:
    _stage_contents(conn)
    verify = _verify_pairs(conn, ctx, settings)
    _backfill_blockiness(conn, ctx, settings)
    _clusters(conn, ctx)
    _make_groups(conn, ctx, verify)
    ctx.check()
    ctx.progress(stage="publish")
    _publish(conn)
    return {key: conn.execute(sql).fetchone()[0] for key, sql in {
        "pairs": "SELECT count(*) FROM dup_pairs",
        "exact_groups": "SELECT count(*) FROM dup_groups WHERE kind='exact'",
        "visual_groups": "SELECT count(*) FROM dup_groups WHERE kind='visual'",
    }.items()}
