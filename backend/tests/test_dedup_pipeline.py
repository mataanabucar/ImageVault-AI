"""Dedup integration on the synthetic library; no scanner or real drives."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import runpy

from blake3 import blake3
from PIL import Image, ImageDraw
import pytest

from imagevault.config import Settings
from imagevault.db.database import connect, init_db, to_signed64, transaction, utcnow
from imagevault.dedup.candidates import embedding_proposals
from imagevault.dedup.engine import _clusters, _stage_contents, run_dedup
from imagevault.dedup.relations import DUPLICATE_RELATIONS, ThumbnailVerifier
from imagevault.jobs.context import NullJobContext
from imagevault.media.analysis import analyze
from imagevault.media.types import DecodedImage
from imagevault.safety import open_source_readonly

make_fixtures = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/make_fixtures.py"))["make_fixtures"]


@pytest.fixture
def library(tmp_path, request):
    root = tmp_path / "sources"
    expected = make_fixtures(root)
    if getattr(request, "param", None) == "local":
        _add_local_changes(root, expected)
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_dirs()
    init_db(settings.db_path)
    conn = connect(settings.db_path)
    stamp = utcnow()
    with transaction(conn):
        src = conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(root), stamp)).lastrowid
        ids = {}
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root).as_posix()
            if not path.is_file() or rel in ["expected.json", *expected["excluded_paths"], *expected["corrupt_paths"]]:
                continue
            with open_source_readonly(path) as handle:
                digest = blake3(handle.read()).hexdigest()
                handle.seek(0)
                img = Image.open(handle)
                fmt = "raw" if path.suffix == ".dng" else img.format.lower()
                exif = img.getexif()
                exif = {tag: exif.get(key) for tag, key in
                        [("camera_make", 271), ("camera_model", 272), ("capture_time", 36867)] if key in exif}
                if "capture_time" in exif:
                    exif["capture_time"] = datetime.strptime(exif["capture_time"], "%Y:%m:%d %H:%M:%S").isoformat()
                tables = list(img.quantization.values()) if hasattr(img, "quantization") else None
                pixels = img.convert("RGB")
            stat = path.stat()
            old = conn.execute("SELECT id FROM contents WHERE blake3=?", (digest,)).fetchone()
            if old:
                key = old[0]
            else:
                decoded = DecodedImage(pixels, fmt, pixels.width, pixels.height, "RGB", 8, False,
                                       jpeg_quant_tables=tables)
                signature = analyze(decoded)
                thumb = settings.thumbs_dir / digest[:2] / (digest + ".webp")
                thumb.parent.mkdir(exist_ok=True)
                pixels.thumbnail((384, 384), Image.Resampling.LANCZOS)
                pixels.save(thumb, quality=82)
                q = signature.quality
                key = conn.execute("""
                    INSERT INTO contents(blake3,size,format,width,height,decode_status,bit_depth,phash,dhash,pdq,
                        pdq_quality,color_sig,capture_time,camera_make,camera_model,exif_json,thumb_path,quality_score,
                        sharpness,noise,jpeg_quality_est,upscale_score,watermark_score,quality_json,created_at)
                    VALUES (?,?,?,?,?,'ok',8,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (digest, stat.st_size, fmt, decoded.width, decoded.height,
                      to_signed64(signature.phash), to_signed64(signature.dhash), signature.pdq,
                      signature.pdq_quality, signature.color_sig, exif.get("capture_time"),
                      exif.get("camera_make"), exif.get("camera_model"), json.dumps(exif),
                      str(thumb.relative_to(settings.data_dir)), q.quality_score, q.sharpness, q.noise,
                      q.jpeg_quality_est, q.upscale_score, q.watermark_score, json.dumps(asdict(q)), stamp)).lastrowid
            ids[rel] = key
            conn.execute("""
                INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,status,
                                  origin,origin_score,first_seen_at,last_seen_at)
                VALUES (?,?,?,?,?,?,?,?,?,'analyzed','user',?,?,?)
            """, (src, str(path), str(path).casefold(), rel, str(path.parent), path.name, stat.st_size,
                  stat.st_mtime_ns, key, 0.98 if rel.startswith("Pictures/") else 0.8, stamp, stamp))
    try:
        yield conn, settings, root, expected, ids
    finally:
        conn.close()



def _add_local_changes(root, expected):
    with open_source_readonly(root / expected["recommended_original"]) as handle:
        with Image.open(handle) as original:
            exif = original.getexif()
            frame = original.copy()
    tweak = frame.copy()
    x, y = 470, 90
    changed = tweak.crop((x, y, x + 28, y + 28)).point(lambda value: min(255, value + 56))
    tweak.paste(changed, (x, y))
    tweak.save(root / "Pictures/local-retouch.jpg", quality=95)
    for name, shift in (("local-burst-a", 0), ("local-burst-b", 28)):
        shot = frame.copy()
        draw = ImageDraw.Draw(shot)
        draw.ellipse((850 + shift, 255, 876 + shift, 277), fill=(45, 53, 60))
        shot.save(root / f"Pictures/{name}.jpg", quality=95, exif=exif)


@pytest.mark.parametrize("library", ["local"], indirect=True)
def test_local_variations_pass_thumbnail_but_cannot_confirm(library):
    conn, settings, _, expected, ids = library
    context = NullJobContext()
    run_dedup(conn, context, settings)
    assert not context.errors
    verifier = ThumbnailVerifier(settings.data_dir, context.error)
    cases = [
        (expected["recommended_original"], "Pictures/local-retouch.jpg", "edited"),
        ("Pictures/local-burst-a.jpg", "Pictures/local-burst-b.jpg", "similar"),
    ]
    for left, right, relation in cases:
        a, b = sorted((ids[left], ids[right]))
        images = [conn.execute("SELECT * FROM contents WHERE id=?", (key,)).fetchone() for key in (a, b)]
        thumbnail = verifier.verify(*images)
        assert thumbnail and thumbnail[0] in DUPLICATE_RELATIONS
        pair = conn.execute("SELECT relation,details_json FROM dup_pairs WHERE a_id=? AND b_id=?", (a, b)).fetchone()
        assert pair["relation"] == relation
        assert json.loads(pair["details_json"])["max_tile_mae"] > 8
        assert not conn.execute("""
            SELECT 1 FROM dup_groups g JOIN dup_members a ON a.group_id=g.id
            JOIN dup_members b ON b.group_id=g.id
            WHERE g.status='confirmed' AND a.content_id=? AND b.content_id=?
            AND a.role<>'variant' AND b.role<>'variant'
        """, (a, b)).fetchone()


def test_raw_and_jpeg_need_pixel_evidence(library):
    conn, settings, _, expected, ids = library
    raw, true_jpeg = (ids[p] for p in expected["raw_jpeg"])
    other_jpeg = ids[expected["burst"][-1]]
    conn.execute("""
        UPDATE contents SET (capture_time,camera_model,camera_make)=(
            SELECT capture_time,camera_model,camera_make FROM contents WHERE id=?
        ) WHERE id=?
    """, (raw, other_jpeg))
    run_dedup(conn, NullJobContext(), settings)
    for jpeg, valid in [(true_jpeg, True), (other_jpeg, False)]:
        pair = conn.execute("SELECT ssim,details_json FROM dup_pairs WHERE a_id=? AND b_id=?",
                            sorted((raw, jpeg))).fetchone()
        if valid:
            assert json.loads(pair["details_json"])["raw_jpeg"]
            assert pair["ssim"] >= 0.965
        else:
            assert pair is None or not json.loads(pair["details_json"]).get("raw_jpeg")


def test_fixture_precision_recall_and_variants(library):
    conn, settings, _, expected, ids = library
    result = run_dedup(conn, NullJobContext(), settings)
    original = ids[expected["recommended_original"]]
    wanted = {original, *(ids[p] for p in expected["duplicates"])}
    true_pairs = {tuple(sorted((a,b))) for a in wanted for b in wanted if a < b}
    actual = set()
    for _, members_json in conn.execute("""
        SELECT group_id,group_concat(content_id) FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
        WHERE g.kind='visual' AND m.role IN ('keep','duplicate') GROUP BY group_id
    """):
        keys = [int(key) for key in members_json.split(",")]
        actual.update((a,b) for a in keys for b in keys if a < b)
    hit = len(actual & true_pairs)
    print(f"GROUP pair TP={hit} FP={len(actual-true_pairs)} FN={len(true_pairs-actual)}")
    print(f"GROUP precision={hit/max(1,len(actual)):.3f}, recall={hit/len(true_pairs):.3f} ({result})")
    marks = ",".join("?" for _ in DUPLICATE_RELATIONS)
    actual_links = {tuple(row) for row in conn.execute(
        f"SELECT a_id,b_id FROM dup_pairs WHERE relation IN ({marks})", tuple(DUPLICATE_RELATIONS))}
    hits = len(actual_links & true_pairs)
    print(f"VERIFIED pairs TP={hits} FP={len(actual_links-true_pairs)} FN={len(true_pairs-actual_links)}")
    print(f"VERIFIED precision={hits/max(1,len(actual_links)):.3f}, recall={hits/len(true_pairs):.3f}")
    for path, relation in {**expected["duplicates"], **expected["variants"]}.items():
        a, b = sorted((original, ids[path]))
        pair = conn.execute("SELECT relation,details_json FROM dup_pairs WHERE a_id=? AND b_id=?", (a,b)).fetchone()
        assert pair and pair["relation"] == relation, (path, tuple(pair) if pair else None)
    assert actual == true_pairs
    assert actual_links == true_pairs
    assert result["exact_groups"] == 1
    exact_members = ids[expected["exact_groups"][0][0]]
    assert {ids[p] for p in expected["exact_groups"][0]} == {exact_members}
    assert conn.execute("""SELECT recommended_content_id FROM dup_groups WHERE kind='visual' AND status='confirmed'
                           ORDER BY id LIMIT 1""").fetchone()[0] == original
    for key in [*(ids[path] for path in expected["variants"]), ids[expected["raw_jpeg"][1]]]:
        assert conn.execute("SELECT 1 FROM dup_members WHERE content_id=? AND role='variant'", (key,)).fetchone()
    burst = tuple(sorted(ids[p] for p in expected["burst"]))
    assert conn.execute("SELECT relation FROM dup_pairs WHERE a_id=? AND b_id=?", burst).fetchone()[0] == "similar"
    assert not conn.execute("""SELECT 1 FROM dup_members a JOIN dup_members b ON a.group_id=b.group_id
                               WHERE a.content_id=? AND b.content_id=?""", burst).fetchone()


def test_complete_link_refuses_a_b_c_chain(library):
    conn, _, _, expected, ids = library
    a, b, c = sorted(ids[p] for p in list(expected["duplicates"])[:3])
    _stage_contents(conn)
    conn.executemany("INSERT INTO ws_b_pairs VALUES (?,?,0,0,.99,'recompressed',?,'{}')",
                     [(a,b,.99), (b,c,.98)])
    _clusters(conn, NullJobContext())
    assert conn.execute("SELECT count(*) FROM ws_b_clusters").fetchone()[0] == 2
    assert conn.execute("SELECT root FROM ws_b_clusters WHERE id=?", (c,)).fetchone() is None



def test_tiny_alpha_analysis_is_threadsafe():
    image = Image.new("RGBA", (1, 1), (255, 0, 0, 0))
    decoded = DecodedImage(image, "png", 1, 1, "RGBA", 8, True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        analyzed = list(pool.map(analyze, [decoded] * 8))
    assert all(value == analyzed[0] for value in analyzed)
    assert len(analyzed[0].pdq) == 32
    assert len(analyzed[0].color_sig) == 48
    assert 0 <= analyzed[0].quality.quality_score <= 100


def test_faiss_candidate_hook_uses_compatible_embeddings(library):
    import numpy as np

    conn, _, _, expected, ids = library
    a, b = (ids[path] for path in expected["burst"])
    vector = np.array([0, 1, 0, 0], dtype="<f2").tobytes()
    conn.executemany("INSERT INTO embeddings VALUES (?, 'fixture', 4, ?, 'now')", [(a, vector), (b, vector)])
    _stage_contents(conn)
    assert set(embedding_proposals(conn, NullJobContext(), 1024 * 1024)) == {tuple(sorted((a, b)))}
