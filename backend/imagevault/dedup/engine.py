"""Stage candidate pairs and complete-link groups before atomic publication."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from queue import Empty, SimpleQueue
from threading import Condition, Event, get_ident

from .. import perf
from ..db.database import transaction, utcnow
from ..jobs.context import JobCancelled
from ..quality.recommend import file_preference, recommend
from ..quality.context import content_context
from .candidates import HashIndex, embedding_proposals, signatures
from .profiles import get_profile, variation_verdict
from .relations import (DUPLICATE_RELATIONS, EVIDENCE_VERSION, FINE_EDGE, LOCAL_VERIFICATION_VERSION, Relation,
                        ThumbnailVerifier, distance, local_pixel_verifier, strongest_signal)

ALGO_VERSION = LOCAL_VERIFICATION_VERSION
# Version of the group decision logic stored in recommendation_json ("decision_version").
DECISION_VERSION = 2
_GROUP_LIMIT = 64
_ELIGIBLE_FILE = "f.excluded=0 AND f.status NOT IN ('missing','error')"
# Content fields that thumbnail verification depends on; a cached pair is reused only if unchanged.
_PAIR_INPUTS = ("id", "format", "width", "height", "frames", "capture_time", "camera_make", "camera_model",
                "upscale_score", "thumb_path")

EXPLANATIONS = {
    "verified_equivalent": "Verified duplicate; equivalent quality",
    "verified_higher_fidelity": "Verified duplicate; higher-fidelity original selected",
    "verified_tradeoff": "Verified duplicate; versions trade off quality signals, so both are kept for review",
    "meaningful_variation": "Meaningful visual differences detected",
    "insufficient_evidence": "Insufficient evidence; manual review required",
}


def _pair_inputs(a, b) -> str:
    payload = json.dumps([[row[k] for k in _PAIR_INPUTS] for row in (a, b)], default=str)
    return hashlib.blake2b(payload.encode(), digest_size=8).hexdigest()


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


def _cached_pair(conn, a, b, inputs, profile):
    """A pair verified by an earlier run with the same algorithm, unchanged inputs and (for
    pixel-verified pairs) the same evidence version and profile. Re-analysis reuses it instead of
    decoding the sources again."""
    row = conn.execute("""SELECT * FROM main.dup_pairs WHERE a_id=? AND b_id=? AND algo_version=?""",
                       (a["id"], b["id"], ALGO_VERSION)).fetchone()
    if row is None:
        return None
    details = json.loads(row["details_json"] or "{}")
    if details.get("inputs") != inputs:
        return None
    if "max_tile_mae" in details and (details["max_tile_mae"] is None or details.get("evidence") != EVIDENCE_VERSION
                                      or details.get("profile") != profile.key):
        return None
    return row


def _verify_pairs(conn, ctx, settings):
    index = HashIndex(conn, settings.prefs)
    workers = max(1, settings.limits.cpu_workers)
    owner = get_ident()
    stopping = Event()
    errors = SimpleQueue()
    ram_bytes = max(1, int(settings.limits.ram_budget_gb * 1024 ** 3))
    cache_bytes = ram_bytes // 8
    active_budget = ram_bytes - cache_bytes
    memory = Condition()
    active_bytes = 0

    def stop_workers():
        with memory:
            stopping.set()
            memory.notify_all()

    # JobContext can write to its own SQLite connection.
    def report_error(*error):
        if get_ident() == owner:
            ctx.error(*error)
        else:
            errors.put(error)

    def drain_errors():
        while True:
            try:
                error = errors.get_nowait()
            except Empty:
                return
            ctx.error(*error)

    def check_source():
        if get_ident() == owner:
            try:
                ctx.check()
            except JobCancelled:
                stop_workers()
                raise
        elif stopping.is_set():
            raise JobCancelled()

    @contextmanager
    def reserve_pixels(a, b):
        nonlocal active_bytes
        # Allow for source decode/conversion buffers, then RGBA views and evidence scratch
        # at the normalized resolution. Cache hits may outlive their cache entries.
        pixels = (row["width"] * row["height"] for row in (a, b))
        estimated_bytes = sum(32 * area + 40 * min(area, FINE_EDGE ** 2) for area in pixels)
        # Oversized pairs occupy the whole budget and run by themselves.
        reserved = min(estimated_bytes, active_budget)
        with memory:
            memory.wait_for(lambda: stopping.is_set() or active_bytes + reserved <= active_budget)
            if stopping.is_set():
                raise JobCancelled()
            active_bytes += reserved
        try:
            check_source()
            yield
        finally:
            with memory:
                active_bytes -= reserved
                memory.notify_all()

    verifier = ThumbnailVerifier(settings.data_dir, report_error)
    compare_pixels = local_pixel_verifier(settings, report_error, check_source, cache_bytes=cache_bytes)
    profile = get_profile(settings.prefs.dedup_profile)
    reused = [0]

    @lru_cache(maxsize=128)
    def pixel_sources(key):
        return tuple(conn.execute(f"""
            SELECT f.path,f.size,f.mtime_ns,s.path AS root FROM files f
            JOIN sources s ON s.id=f.source_id WHERE f.content_id=? AND {_ELIGIBLE_FILE}
            ORDER BY f.id LIMIT 8
        """, (key,)))

    def prepare(a, b):
        inputs = _pair_inputs(a, b)
        cached = _cached_pair(conn, a, b, inputs, profile)
        if cached is not None:
            reused[0] += 1
            perf.record("dedup.pair_cache_hit", 0.0)
            cached = tuple(cached[k] for k in ("a_id", "b_id", "phash_dist", "pdq_dist", "ssim", "relation",
                                               "confidence", "details_json"))
        return a, b, inputs, cached

    def compute(a, b, inputs, a_sources, b_sources):
        check_source()
        with perf.stage("dedup.verify_thumbnail"):
            result = verifier.verify(a, b)
        if result is None:
            return
        relation, confidence, ssim, details = result
        details["inputs"] = inputs
        if relation in DUPLICATE_RELATIONS:
            with reserve_pixels(a, b), perf.stage("dedup.verify_full_image"):
                evidence = compare_pixels(a["id"], b["id"], a_sources, b_sources,
                                          upscaled=relation == Relation.UPSCALED or
                                          max(a["upscale_score"] or 0, b["upscale_score"] or 0) >= 0.48)
            if evidence is None:
                details["max_tile_mae"] = None
                relation, confidence = Relation.SIMILAR, 0.80
            else:
                # Identity (thumbnail + full-frame verification) and meaningful variation are
                # judged separately: harmless codec noise keeps the duplicate relation; a real
                # change makes it a variant; in between the pair stays a duplicate candidate that
                # cannot be confirmed automatically.
                verdict = variation_verdict(evidence["variation"], profile)
                details.update(evidence, profile=profile.key, variation_verdict=verdict)
                if evidence["max_tile_mae"] > evidence["tile_limit"] or verdict == "meaningful":
                    same_second = a["capture_time"] and a["capture_time"] == b["capture_time"]
                    relation, confidence = (Relation.SIMILAR if same_second else Relation.EDITED), 0.86
        pa, da = signatures(a)
        pb, db = signatures(b)
        return (a["id"], b["id"], distance(pa, pb), distance(da, db),
                ssim, relation, confidence, json.dumps(details))

    def compute_args(a, b, inputs):
        return a, b, inputs, pixel_sources(a["id"]), pixel_sources(b["id"])

    def store(row):
        if row is not None:
            conn.execute("INSERT OR IGNORE INTO ws_b_pairs VALUES (?,?,?,?,?,?,?,?)", row)

    def verify(a, b):
        a, b, inputs, cached = prepare(a, b)
        row = cached if cached is not None else compute(*compute_args(a, b, inputs))
        check_source()
        store(row)

    verify.reused = reused

    def store_next(pending):
        row, future = pending.popleft()
        if future is not None:
            while not wait((future,), timeout=0.05).done:
                check_source()
                drain_errors()
            row = future.result()
        check_source()
        drain_errors()
        store(row)

    def verify_batch(pool, pairs):
        if pool is None:
            for a, b, inputs, cached in pairs:
                check_source()
                row = cached if cached is not None else compute(*compute_args(a, b, inputs))
                check_source()
                store(row)
            return
        # Keep the submission window bounded and drain it in proposal order.
        pending = deque()
        for a, b, inputs, cached in pairs:
            check_source()
            future = None if cached is not None else pool.submit(compute, *compute_args(a, b, inputs))
            pending.append((cached, future))
            if len(pending) >= 2 * workers:
                store_next(pending)
        while pending:
            store_next(pending)

    total = conn.execute("SELECT count(*) FROM ws_b_contents").fetchone()[0]
    ctx.progress(done=0, total=total, stage="verify")
    last = 0
    done = 0
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while True:
            rows = conn.execute("SELECT * FROM ws_b_contents WHERE id>? ORDER BY id LIMIT 32", (last,)).fetchall()
            if not rows:
                break
            # Deferred BEGIN lets this batch update temp tables while the job
            # context records errors independently in the main database.
            conn.execute("BEGIN")
            with conn:
                pairs = []
                pixel_sources.cache_clear()
                for b in rows:
                    check_source()
                    last = b["id"]
                    with perf.stage("dedup.candidates"):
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
                        check_source()
                        a = _content(conn, key)
                        if extra or index.within_radius(a, b):
                            pairs.append(prepare(a, b))
                verify_batch(pool, pairs)
                done += len(rows)
            ctx.progress(done=done, stage="verify")
            ctx.checkpoint({"stage": "verify", "through_content_id": last, "restart_stage": True})
    except BaseException:
        stop_workers()
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    pixel_sources.cache_clear()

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


def _recommend_group(conn, members, variants=(), profile=None):
    upscaled = set()
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            pair = _pair(conn, a, b)
            if pair and pair["relation"] == Relation.UPSCALED:
                upscaled.add(json.loads(pair["details_json"])["upscaled_id"])
    rows = [_content(conn, key) for key in members]
    context = {}
    for row in rows:
        files = content_files(conn, row["id"])
        # Stable fallback for the tie-break: the case-folded preferred path, then the content id.
        context[row["id"]] = content_context(files, row["format"]) | {
            "stable_key": min((f["path"].casefold() for f in files), default="")}
    return recommend(rows, preserve=variants, upscaled=upscaled, context=context,
                     tolerance=(profile or get_profile(None)).tolerance)


def _pair_identity(link, details) -> float:
    """Identity confidence of a verified pair from independent evidence: thumbnail SSIM
    verification (pair confidence), perceptual-hash agreement and full-image multi-scale SSIM.
    Heuristic; compared against the profile's min_identity."""
    phash = link["phash_dist"]
    hash_factor = 1 - 0.06 * min(1.5, phash / 12) if phash is not None else 0.97
    ms_ssim = details.get("ms_ssim")
    structure = 1 - 0.08 * min(1.0, max(0.0, (0.995 - ms_ssim) / 0.03)) if ms_ssim is not None else 0.97
    return float(link["confidence"]) * hash_factor * structure


def _group_decision(conn, members, winner, keeps, rec, profile):
    """Separate duplicate identity, meaningful variation and quality preference for a cluster of
    verified duplicate edges. Comparable quality never makes the group uncertain; only
    ambiguous identity/variation evidence does."""
    identity, variation, info, ambiguous = 1.0, 0.0, {}, {}
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            link = _pair(conn, a, b)
            details = json.loads(link["details_json"] or "{}")
            verdict = details.get("variation_verdict") or "unverified"
            if verdict != "harmless":
                signal = strongest_signal(details)
                for key in (a, b):
                    if key != winner:
                        ambiguous.setdefault(key, signal or "full-image evidence unavailable")
            # Weakest identity edge anywhere in the group (complete linkage: every pair exists).
            pair_identity = _pair_identity(link, details)
            identity = min(identity, pair_identity)
            if winner in (a, b):
                other = b if a == winner else a
                variation = max(variation, details.get("variation") or 0.0)
                info[str(other)] = {"identity": round(pair_identity, 4),
                                    "variation": details.get("variation"), "verdict": verdict,
                                    "signal": strongest_signal(details)}
    others = [key for key in members if key != winner]
    if ambiguous or identity < profile.min_identity:
        decision, status = "insufficient_evidence", "uncertain"
        keeps = set(members)
    elif rec.get("tradeoffs"):
        decision, status = "verified_tradeoff", "confirmed"
    elif set(others) <= set(rec.get("equivalent", [])):
        decision, status = "verified_equivalent", "confirmed"
    else:
        decision, status = "verified_higher_fidelity", "confirmed"
    explanation = EXPLANATIONS[decision]
    if decision == "insufficient_evidence":
        detail = "; ".join(f"#{key}: {signal}" for key, signal in sorted(ambiguous.items()))
        explanation += f" (possible meaningful change: {detail})" if detail else " (weak identity evidence)"
    rec = rec | {"decision": decision, "explanation": explanation, "auto_status": status,
                 "confident": status == "confirmed" and not rec.get("tradeoffs"),
                 "identity_confidence": round(identity, 4), "variation_confidence": round(variation, 4),
                 "ambiguous": sorted(ambiguous), "members": info, "profile": profile.name,
                 "decision_version": DECISION_VERSION}
    rec["reasons"] = [explanation, *rec.get("reasons", [])]
    return status, keeps, rec, identity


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


def _make_groups(conn, ctx, verify, profile=None):
    profile = profile or get_profile(None)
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
            anchor, _, _ = _recommend_group(conn, [a, b], profile=profile)
        variant = b if a == anchor else a
        if variant in roots and len(roots) == 1 and not is_raw_pair:
            continue
        conn.execute("INSERT OR IGNORE INTO ws_b_variants VALUES (?,?,?)", (variant, anchor, roots.get(anchor)))

    ctx.progress(stage="groups")
    for (root,) in conn.execute("SELECT DISTINCT root FROM ws_b_clusters ORDER BY root"):
        ctx.check()
        members = [r[0] for r in conn.execute("SELECT id FROM ws_b_clusters WHERE root=?", (root,))]
        winner, keeps, rec = _recommend_group(conn, members, profile=profile)
        status, keeps, rec, confidence = _group_decision(conn, members, winner, keeps, rec, profile)
        visual = [(winner, "anchor", 1.0, "keep")]
        for key in members:
            if key != winner:
                link = _pair(conn, winner, key)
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
        _stage_group(conn, "visual", winner, winner, confidence, status, rec, visual)

    for variant, anchor, root in conn.execute("SELECT * FROM ws_b_variants WHERE root IS NULL OR root<>-1"):
        ctx.check()
        pair = _pair(conn, anchor, variant)
        signal = strongest_signal(json.loads(pair["details_json"] or "{}"))
        explanation = EXPLANATIONS["meaningful_variation"] + (f" ({pair['relation']}: {signal})" if signal
                                                              else f" ({pair['relation']})")
        rec = {"reasons": [explanation, "Retain both versions for review"], "confident": False, "scores": {},
               "decision": "meaningful_variation", "explanation": explanation, "auto_status": "uncertain",
               "profile": profile.name, "decision_version": DECISION_VERSION}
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
    with perf.stage("dedup.stage_contents", 0):
        _stage_contents(conn)
    with perf.stage("dedup.verify_total", 0):
        verify = _verify_pairs(conn, ctx, settings)
    with perf.stage("dedup.blockiness_backfill", 0):
        _backfill_blockiness(conn, ctx, settings)
    with perf.stage("dedup.clusters", 0):
        _clusters(conn, ctx)
    with perf.stage("dedup.groups_recommend", 0):
        _make_groups(conn, ctx, verify, get_profile(settings.prefs.dedup_profile))
    ctx.check()
    ctx.progress(stage="publish")
    with perf.stage("dedup.publish", 0):
        _publish(conn)
    result = {key: conn.execute(sql).fetchone()[0] for key, sql in {
        "pairs": "SELECT count(*) FROM dup_pairs",
        "exact_groups": "SELECT count(*) FROM dup_groups WHERE kind='exact'",
        "visual_groups": "SELECT count(*) FROM dup_groups WHERE kind='visual'",
    }.items()}
    result["pairs_reused"] = verify.reused[0]
    result["profile"] = get_profile(settings.prefs.dedup_profile).name
    return result
