"""Duplicate identity vs meaningful variation vs quality preference.

Regression for the observed real-world group: two 2959x3779 JPEGs (q71, 249 KB / 247 KB, quality
64.0 / 63.9, sharpness 36.1 / 36.0, relation 'recompressed', similarity 0.99) were reported as
"uncertain" and both kept, only because their quality scores were within the 2.75-point
"close contender" band of recommend(). Comparable quality must select one representative
deterministically, never make a verified duplicate group uncertain.
"""
from __future__ import annotations

import hashlib
import io
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from imagevault.api.routes.sources import _register_source
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db
from imagevault.dedup.engine import run_dedup
from imagevault.dedup.profiles import PROFILES, get_profile, variation_verdict
from imagevault.dedup.engine import _pair_identity
from imagevault.dedup.relations import FINE_EDGE, fine_evidence, pixel_evidence
from imagevault.jobs.context import NullJobContext
from imagevault.quality import context as qctx
from imagevault.quality.classify import ARCHIVAL_MASTER, EQUIVALENT, REDUNDANT, classify_group
from imagevault.quality.recommend import recommend
from imagevault.scanner import pipeline
from imagevault.scanner.identity import source_snapshot


# ------------------------------------------------------------------ synthetic images
def _portrait(seed=3, size=(1200, 1530)):
    rng = np.random.default_rng(seed)
    w, h = size
    y, x = np.mgrid[:h, :w].astype(np.float32)
    background = np.stack([200 - y * 0.02, 200 - y * 0.024, 215 - y * 0.016], -1)
    centre = w / 2 + 60 * np.sin(y / 250)
    body = np.abs(x - centre) < (w * 0.28 + 40 * np.sin(y / 350))
    shade = 1 - 0.35 * ((x - centre) / (w * 0.3)) ** 2
    img = np.where(body[..., None], np.stack([190 * shade, 130 * shade, 100 * shade], -1), background)
    img[body & (y > h * 0.25) & (y < h * 0.55)] = [20, 18, 20]
    img += rng.normal(0, 2.5, img.shape)
    texture = np.asarray(Image.fromarray(rng.normal(128, 30, (h, w)).clip(0, 255).astype(np.uint8))
                         .filter(ImageFilter.GaussianBlur(2)), np.float32) - 128
    img += texture[..., None] * body[..., None] * 0.4
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(25):
        px, py = rng.integers(int(w * .3), int(w * .7)), rng.integers(int(h * .1), int(h * .9))
        draw.ellipse((px, py, px + 6, py + 6), fill=(110, 70, 55))
    return im.filter(ImageFilter.GaussianBlur(0.8))


def _scene(seed=5, motion=0, size=(1200, 800)):
    rng = np.random.default_rng(seed)
    w, h = size
    y, x = np.mgrid[:h, :w]
    base = np.stack((65 + y * 0.2 + 18 * np.sin(x / 210), 113 + y * 0.12 + 15 * np.cos(x / 240),
                     178 - y * 0.05 + 16 * np.sin(x / 300)), -1)
    im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(140):
        cx, cy, r = rng.integers(16, w - 16), rng.integers(h // 3, h - 12), rng.integers(4, 40)
        tone = tuple(int(v) for v in rng.integers([30, 50, 20], [160, 155, 91]))
        draw.polygon([(cx, cy - 2 * r), (cx - r, cy + r), (cx + r, cy + r)], fill=tone)
    pos = 400 + motion
    draw.rounded_rectangle((pos, 560, pos + 180, 640), radius=14, fill=(164, 41, 33))
    noise = rng.normal(0, 3, (h, w, 1))
    return Image.fromarray((np.asarray(im, np.float32) + noise).clip(0, 255).astype(np.uint8))


def _encode(image, fmt, **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **kwargs)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _rgba(image, edge=768):
    image = image.copy()
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGBA"))


def _verdict(a, b, profile="balanced"):
    """Same combination as relations.local_pixel_verifier: 768 px overview + fine detail pass."""
    evidence = pixel_evidence(_rgba(a), _rgba(b), upscaled=False)
    fine = fine_evidence(_rgba(a, FINE_EDGE), _rgba(b, FINE_EDGE))
    if fine is not None:
        evidence["variation"] = max(evidence["variation"], fine["variation"])
        evidence["fine"] = fine
    return variation_verdict(evidence["variation"], get_profile(profile)), evidence


def _document(digit="1"):
    im = Image.new("RGB", (2480, 3508), (250, 250, 247))
    draw = ImageDraw.Draw(im)
    rng = np.random.default_rng(4)
    for line in range(60):
        words = " ".join("".join(chr(97 + int(c)) for c in rng.integers(0, 26, rng.integers(2, 9)))
                         for _ in range(9))
        draw.text((180, 200 + 52 * line), words, fill=(25, 25, 30), font_size=30)
    draw.text((1800, 3200), f"Total: ${digit}250.00", fill=(20, 20, 20), font_size=32)
    return im


def _mole(image):
    out = image.copy()
    w, h = out.size
    ImageDraw.Draw(out).ellipse((w * .5, h * .4, w * .5 + 22, h * .4 + 22), fill=(90, 60, 50))
    return out


# ------------------------------------------------------------------ evidence: harmless vs meaningful
@pytest.mark.parametrize("make", ["portrait", "scene"])
def test_compression_and_conversion_noise_is_harmless(make):
    base = _portrait() if make == "portrait" else _scene()
    q71 = _encode(base, "JPEG", quality=71)
    harmless = {
        "jpeg q71 recompressed at q71": (q71, _encode(q71, "JPEG", quality=71)),
        "two independent q71/q72 encodes": (q71, _encode(base, "JPEG", quality=72)),
        "minor artifacts q95 vs q40": (_encode(base, "JPEG", quality=95), _encode(base, "JPEG", quality=40)),
        "png vs lossless webp": (base, _encode(base, "WEBP", lossless=True)),
        "png vs webp q90": (base, _encode(base, "WEBP", quality=90)),
        "png vs half-size jpeg": (base, _encode(base.resize((base.width // 2, base.height // 2),
                                                            Image.Resampling.LANCZOS), "JPEG", quality=85)),
    }
    for name, (a, b) in harmless.items():
        verdict, evidence = _verdict(a, b)
        assert verdict == "harmless", (name, evidence)


@pytest.mark.parametrize("make", ["portrait", "scene"])
def test_meaningful_changes_are_detected_by_independent_signals(make):
    base = _portrait() if make == "portrait" else _scene()
    w, h = base.size
    brighter = base.copy()
    box = (int(w * .4), int(h * .3), int(w * .4) + 100, int(h * .3) + 100)
    brighter.paste(brighter.crop(box).point(lambda v: min(255, v + 25)), box[:2])
    graded = np.asarray(base, np.float32) * np.array([1.06, 1.0, 0.94])
    meaningful = {
        "retouch: added mark": _mole(base),
        "retouch: local brighten": brighter,
        "colour grade": Image.fromarray(graded.clip(0, 255).astype(np.uint8)),
        "crop 3% rescaled to same size": base.crop((int(w * .03), int(h * .03), w, h)).resize((w, h)),
    }
    for name, changed in meaningful.items():
        verdict, evidence = _verdict(base, _encode(changed, "JPEG", quality=92))
        assert verdict == "meaningful", (name, evidence)


def test_burst_frames_and_subtle_retouch_differ_even_below_legacy_tile_limit():
    verdict, evidence = _verdict(_scene(motion=0), _scene(motion=8))
    assert verdict == "meaningful", evidence
    # A small added mark on smooth skin stays below the legacy single tile threshold (ratio < 1)
    # but is caught by structural/localization evidence.
    verdict, evidence = _verdict(_portrait(), _encode(_mole(_portrait()), "JPEG", quality=92))
    assert verdict == "meaningful" and evidence["tile_ratio"] < 1.0, evidence


def test_small_edits_invisible_at_overview_scale_are_caught_at_full_detail():
    # Review finding: a 12 px mark on a 1200 px portrait and one changed digit on a scanned A4 page
    # pass the 768 px overview; the same-size fine pass must flag them.
    portrait = _portrait()
    w, h = portrait.size
    marked = portrait.copy()
    ImageDraw.Draw(marked).ellipse((w * .5, h * .4, w * .5 + 12, h * .4 + 12), fill=(90, 60, 50))
    for name, a, b in (
        ("12 px mark", _encode(portrait, "JPEG", quality=92), _encode(marked, "JPEG", quality=92)),
        ("digit 1->7", _encode(_document("1"), "JPEG", quality=92), _encode(_document("7"), "JPEG", quality=92)),
        ("digit 1->7 at q60", _encode(_document("1"), "JPEG", quality=60), _encode(_document("7"), "JPEG", quality=60)),
    ):
        overview = pixel_evidence(_rgba(a), _rgba(b), upscaled=False)
        verdict, evidence = _verdict(a, b)
        assert overview["variation"] < 0.35, (name, "overview alone misses it; test is meaningful")
        assert verdict == "meaningful", (name, evidence.get("fine"))
    # Real library group #144: two q71 encodes differed by ~3 grey levels in one tile with structure,
    # edges and colour intact. A concentrated but sub-visible difference alone is codec noise.
    base = np.asarray(portrait, np.float32)
    yy, xx = np.mgrid[:h, :w]
    blob = 6.0 * np.exp(-(((xx - w * .55) ** 2 + (yy - h * .45) ** 2) / (2 * 14.0 ** 2)))  # tile ~3.3, loc ~6.5
    faint = Image.fromarray(np.clip(base + blob[..., None], 0, 255).astype(np.uint8))
    verdict, evidence = _verdict(_encode(portrait, "JPEG", quality=71), _encode(faint, "JPEG", quality=71))
    assert verdict == "harmless", evidence.get("fine")
    # ...while compression of the same document stays harmless at full detail.
    page = _document()
    for a, b in ((_encode(page, "JPEG", quality=90), _encode(page, "JPEG", quality=40)),
                 (page, _encode(page, "WEBP", quality=80))):
        verdict, evidence = _verdict(a, b)
        assert verdict == "harmless", evidence.get("fine")


def test_identity_reflects_hash_and_structure_evidence():
    link = {"confidence": 0.989, "phash_dist": 2}
    assert _pair_identity(link, {"ms_ssim": 0.999}) >= PROFILES["conservative"].min_identity
    far = _pair_identity({"confidence": 0.989, "phash_dist": 10}, {"ms_ssim": 0.999})
    assert PROFILES["aggressive"].min_identity <= far < PROFILES["balanced"].min_identity
    assert _pair_identity(link, {"ms_ssim": 0.95}) < PROFILES["balanced"].min_identity


def test_profiles_order_thresholds():
    c, b, a = PROFILES["conservative"], PROFILES["balanced"], PROFILES["aggressive"]
    assert c.harmless_max < b.harmless_max < a.harmless_max
    assert c.meaningful_min < b.meaningful_min < a.meaningful_min
    assert c.min_identity > b.min_identity > a.min_identity
    assert get_profile("nonsense").name == "balanced"
    assert variation_verdict(0.5, c) == "meaningful"
    assert variation_verdict(0.5, b) == "ambiguous"
    assert variation_verdict(0.5, a) == "harmless"


# ------------------------------------------------------------------ preference: deterministic tie-break
def _row(key, **over):
    row = {"id": key, "width": 2959, "height": 3779, "format": "jpeg", "size": 249_000,
           "quality_json": json.dumps({"effective_resolution": 11.18, "details": {}}), "upscale_score": 0.17,
           "jpeg_quality_est": 71, "capture_time": None, "camera_model": None, "camera_make": None,
           "exif_json": "{}", "software": None, "sharpness": 36.1, "noise": 1.0, "bit_depth": 8,
           "watermark_score": 0.0, "decode_status": "ok"}
    return row | over


def test_observed_equivalent_pair_selects_exactly_one_representative():
    rows = [_row(1, size=249_000, sharpness=36.1), _row(2, size=247_000, sharpness=36.0)]
    winner, keeps, rec = recommend(rows)
    assert winner == 1 and keeps == {1}
    assert rec["equivalent"] == [2] and rec["tradeoffs"] == {}
    assert rec["confident"] and rec["tie_break"] == "size"
    # Order-independent and stable.
    assert recommend(list(reversed(rows)))[0] == 1
    # Fully identical except identity: stable fallback (preferred path, then id), not arbitrary.
    twins = [_row(7), _row(3)]
    ctx = {7: {"stable_key": "a/photo.jpg"}, 3: {"stable_key": "b/photo.jpg"}}
    assert recommend(twins, context=ctx)[0] == 7
    assert recommend(twins)[0] == 3


def test_tie_break_order_metadata_before_size_and_tradeoffs_are_kept():
    # Equal fidelity; one copy carries EXIF: metadata completeness decides before file size.
    rows = [_row(1, size=260_000), _row(2, size=240_000, exif_json='{"Software": "x"}')]
    winner, keeps, rec = recommend(rows)
    assert winner == 2 and rec["tie_break"] == "metadata" and keeps == {2}
    # Close overall, but a genuine trade-off (better compression vs more metadata): keep both.
    rows = [_row(1, jpeg_quality_est=86), _row(2, jpeg_quality_est=80, exif_json='{"Model": "R6"}')]
    winner, keeps, rec = recommend(rows)
    assert winner == 1 and rec["tie_break"] == "fidelity"
    assert keeps == {1, 2} and rec["tradeoffs"] == {"2": ["metadata"]} and not rec["confident"]
    # Not close (camera metadata outweighs the compression gap): decisive, the loser's advantage is
    # recorded so its redundancy confidence is discounted, but it is not kept by default.
    rows = [_row(1, jpeg_quality_est=92),
            _row(2, jpeg_quality_est=80, capture_time="2021-05-01T10:00:00", camera_model="R6",
                 exif_json='{"Model": "R6"}')]
    winner, keeps, rec = recommend(rows)
    assert winner == 2 and keeps == {2} and rec["advantages"] == {"1": ["fidelity", "compression"]}


def test_classify_equivalent_quality_duplicate():
    rec = {"decision_version": 2, "decision": "verified_equivalent", "auto_status": "confirmed",
           "explanation": "Verified duplicate; equivalent quality", "reasons": ["Verified duplicate; equivalent quality"],
           "scores": {"1": 40.0, "2": 39.9}, "equivalent": [2], "tradeoffs": {}, "advantages": {},
           "members": {"2": {"identity": 0.99, "variation": 0.0, "verdict": "harmless"}}}
    group = {"recommendation_json": json.dumps(rec), "status": "confirmed", "recommended_content_id": 1,
             "confidence": 0.99}
    members = [_row(1) | {"relation": "anchor", "role": "keep", "similarity": 1.0},
               _row(2, size=247_000) | {"relation": "recompressed", "role": "duplicate", "similarity": 0.99}]
    out = classify_group(group, members, {})
    assert out[1]["classification"] == ARCHIVAL_MASTER
    assert out[1]["reasons"][0] == "Verified duplicate; equivalent quality"
    assert out[2]["classification"] == EQUIVALENT and out[2]["redundant"] and EQUIVALENT in REDUNDANT
    assert out[2]["confidence"] >= 0.9
    # Residual variation discounts redundancy in full: a borderline copy is not bulk-eligible.
    borderline = rec | {"members": {"2": {"identity": 0.99, "variation": 0.2, "verdict": "harmless"}}}
    out = classify_group(group | {"recommendation_json": json.dumps(borderline)}, members, {})
    assert out[2]["confidence"] < 0.9
    # Review finding: a decisively worse copy that alone carries capture metadata is capped below
    # the default bulk threshold.
    advantaged = rec | {"decision": "verified_higher_fidelity", "equivalent": [],
                        "advantages": {"2": ["metadata", "capture"]}, "scores": {"1": 50.0, "2": 44.0}}
    out = classify_group(group | {"recommendation_json": json.dumps(advantaged)}, members, {})
    assert out[2]["redundant"] and out[2]["confidence"] <= 0.85
    assert any("metadata completeness" in r for r in out[2]["reasons"])
    # The same data decided by the pre-fix logic (quality tie -> uncertain) is still shown as such.
    legacy = group | {"status": "uncertain",
                      "recommendation_json": json.dumps({"confident": False, "scores": rec["scores"]})}
    assert all(c["classification"] == "uncertain_match" for c in classify_group(legacy, members, {}).values())


# ------------------------------------------------------------------ end-to-end library
def _snapshot(root):
    return {str(p): (hashlib.blake2b(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _save(path, image, fmt, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, fmt, **kwargs)
    return path


@pytest.fixture
def lib(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)
    settings.ensure_dirs()
    init_db(settings.db_path)
    qctx.clear_caches()
    src = tmp_path / "Models Arranged"
    p = {}
    # Observed case: a q71 JPEG and the same image decoded and re-saved at q71 (same dimensions).
    p["obs_a"] = _save(src / "needs_review" / "bikini-bottoms-4.jpg", _portrait(3), "JPEG", quality=71)
    p["obs_b"] = _save(src / "needs_review" / "bikini-bottoms-2.jpg", Image.open(p["obs_a"]).convert("RGB"),
                       "JPEG", quality=71)
    # Equivalent-quality PNG / lossless WebP conversion of the same pixels.
    art = _scene(11)
    p["png"] = _save(src / "art" / "scene.png", art, "PNG")
    p["webp"] = _save(src / "art" / "scene.webp", art, "WEBP", lossless=True)
    # Identical-resolution compressed copy of a higher-fidelity master.
    photo = _scene(21)
    p["master"] = _save(src / "photos" / "lake.jpg", photo, "JPEG", quality=95)
    p["compressed"] = _save(src / "photos" / "lake-small-file.jpg", photo, "JPEG", quality=60)
    # Subtle retouch of the master (below the legacy tile limit) and a burst frame.
    p["retouch"] = _save(src / "photos" / "lake-retouched.jpg", _mole(photo), "JPEG", quality=95)
    p["burst"] = _save(src / "photos" / "lake-burst.jpg", _scene(21, motion=8), "JPEG", quality=95)
    with closing(connect(settings.db_path)) as conn:
        row, _ = _register_source(conn, str(src), None, False, settings.data_dir, [])
        conn.execute("UPDATE sources SET drive_type='ssd' WHERE id=?", (row["id"],))
        targets = source_snapshot(conn, None)
    before = _snapshot(src)
    ctx = NullJobContext(settings.db_path, {"sources": targets, "run_dedup": False})
    ctx.job_id = 1
    pipeline.run_scan(ctx)
    with closing(connect(settings.db_path)) as conn:
        result = run_dedup(conn, NullJobContext(), settings)
        ids = {k: conn.execute("SELECT content_id FROM files WHERE path=?", (str(v),)).fetchone()[0]
               for k, v in p.items()}
    try:
        yield settings, src, ids, before, result
    finally:
        set_settings(previous)


def _client():
    from imagevault.api.app import create_app
    return TestClient(create_app(), client=("127.0.0.1", 50000), base_url="http://127.0.0.1")


def _group_of(c, content_id):
    for g in c.get("/api/duplicates/groups?kind=visual&limit=200").json()["items"]:
        detail = c.get(f"/api/duplicates/groups/{g['id']}").json()
        if any(m["content_id"] == content_id for m in detail["members"]):
            return detail
    return None


def test_observed_recompressed_pair_is_confirmed_equivalent(lib):
    settings, src, ids, before, _ = lib
    with _client() as c:
        g = _group_of(c, ids["obs_a"])
        assert g is not None
        by = {m["content_id"]: m for m in g["members"]}
        assert set(by) == {ids["obs_a"], ids["obs_b"]}
        assert g["status"] == "confirmed", g["recommendation"]
        rec = g["recommendation"]
        assert rec["decision"] == "verified_equivalent" and rec["confident"]
        assert rec["explanation"] == "Verified duplicate; equivalent quality"
        assert rec["identity_confidence"] >= 0.95 and rec["variation_confidence"] < 0.35
        master = g["recommended_content_id"]
        other = (set(by) - {master}).pop()
        assert by[master]["classification"] == ARCHIVAL_MASTER and by[master]["role"] == "keep"
        assert by[other]["classification"] == EQUIVALENT and by[other]["role"] == "duplicate"
        assert by[other]["redundant"] and by[other]["classification_confidence"] >= 0.9
        # Bulk review with default settings proposes exactly the non-representative copy.
        pv = c.post("/api/duplicates/bulk-review/preview", json={}).json()
        excluded = {e["content_id"] for grp in pv["groups"] for e in grp["exclude"]}
        assert other in excluded and master not in excluded
    with closing(connect(settings.db_path)) as conn:
        # A member the decision keeps by default is never bulk-excluded, at any threshold.
        conn.execute("UPDATE dup_members SET role='keep' WHERE group_id=? AND content_id=?", (g["id"], other))
    with _client() as c:
        pv = c.post("/api/duplicates/bulk-review/preview", json={"min_confidence": 0.5}).json()
        assert other not in {e["content_id"] for grp in pv["groups"] for e in grp["exclude"]}
    with closing(connect(settings.db_path)) as conn:
        # A group decided by the old logic is skipped until it is re-analyzed.
        conn.execute("UPDATE dup_members SET role='duplicate' WHERE group_id=? AND content_id=?", (g["id"], other))
        conn.execute("UPDATE dup_groups SET recommendation_json=json_remove(recommendation_json,'$.decision_version')"
                     " WHERE id=?", (g["id"],))
    with _client() as c:
        pv = c.post("/api/duplicates/bulk-review/preview", json={}).json()
        assert pv["skipped_stale_groups"] >= 1
        assert other not in {e["content_id"] for grp in pv["groups"] for e in grp["exclude"]}
    assert _snapshot(src) == before


def test_conversions_compressed_copies_retouch_and_burst(lib):
    settings, src, ids, before, _ = lib
    with _client() as c:
        g = _group_of(c, ids["png"])
        by = {m["content_id"]: m for m in g["members"]}
        assert g["status"] == "confirmed" and set(by) == {ids["png"], ids["webp"]}
        redundant = [m for m in by.values() if m["content_id"] != g["recommended_content_id"]]
        assert len(redundant) == 1 and redundant[0]["redundant"]
        assert redundant[0]["classification"] in ("exact_duplicate", EQUIVALENT)

        g = _group_of(c, ids["master"])
        by = {m["content_id"]: m for m in g["members"]}
        assert g["status"] == "confirmed" and g["recommended_content_id"] == ids["master"]
        assert by[ids["compressed"]]["classification"] == "compressed_derivative"
        assert g["recommendation"]["decision"] == "verified_higher_fidelity"
        # The subtle retouch is a meaningful variant (never redundant); the burst frame is not a duplicate.
        if ids["retouch"] in by:
            assert by[ids["retouch"]]["classification"] == "meaningful_variant"
            assert not by[ids["retouch"]]["redundant"]
        assert ids["burst"] not in by or by[ids["burst"]]["classification"] == "meaningful_variant"
    with closing(connect(settings.db_path)) as conn:
        pair = conn.execute("SELECT relation,details_json FROM dup_pairs WHERE a_id=? AND b_id=?",
                            sorted((ids["master"], ids["retouch"]))).fetchone()
        assert pair is None or pair["relation"] not in ("recompressed", "visually_identical")
        burst = conn.execute("""SELECT 1 FROM dup_groups g JOIN dup_members a ON a.group_id=g.id
                                JOIN dup_members b ON b.group_id=g.id WHERE a.content_id=? AND b.content_id=?
                                AND a.role IN ('keep','duplicate') AND b.role IN ('keep','duplicate')""",
                             (ids["master"], ids["burst"])).fetchone()
        assert burst is None
    assert _snapshot(src) == before


def test_reanalysis_reuses_cached_evidence_and_preserves_reviews(lib):
    settings, src, ids, before, first = lib
    assert first["pairs_reused"] == 0
    with closing(connect(settings.db_path)) as conn:
        gid = conn.execute("SELECT group_id FROM dup_members WHERE content_id=?", (ids["master"],)).fetchone()[0]
        keep = json.dumps(sorted([ids["master"], ids["compressed"]]))
        conn.execute("UPDATE dup_groups SET status='reviewed',user_keep_json=? WHERE id=?", (keep, gid))
        # Simulate the observed group as decided by the old logic (quality tie -> uncertain, keep all).
        obs = conn.execute("SELECT group_id FROM dup_members WHERE content_id=?", (ids["obs_a"],)).fetchone()[0]
        conn.execute("""UPDATE dup_groups SET status='uncertain',recommendation_json=? WHERE id=?""",
                     (json.dumps({"reasons": ["Leading originals have comparable quality"], "confident": False,
                                  "scores": {}}), obs))
        conn.execute("UPDATE dup_members SET role='keep' WHERE group_id=?", (obs,))

        # Without decoding any source again: make every source unreadable to the verifier.
        import imagevault.dedup.relations as relations
        original = relations.decode_stream

        def refuse(*_a, **_k):
            raise AssertionError("re-analysis must reuse cached pixel evidence")

        relations.decode_stream = refuse
        try:
            second = run_dedup(conn, NullJobContext(), settings)
        finally:
            relations.decode_stream = original
        assert second["pairs_reused"] >= first["pairs"] - 1
        row = conn.execute("SELECT status,user_keep_json FROM dup_groups WHERE id=?", (gid,)).fetchone()
        assert row["status"] == "reviewed" and row["user_keep_json"] == keep
        row = conn.execute("SELECT status,recommendation_json FROM dup_groups WHERE id=?", (obs,)).fetchone()
        assert row["status"] == "confirmed"
        assert json.loads(row["recommendation_json"])["decision"] == "verified_equivalent"
        roles = sorted(r[0] for r in conn.execute("SELECT role FROM dup_members WHERE group_id=?", (obs,)))
        assert roles == ["duplicate", "keep"]
    assert _snapshot(src) == before


def test_profile_setting_and_reset_keep_new_decision(lib):
    settings, src, ids, before, _ = lib
    with _client() as c:
        assert c.put("/api/settings", json={"prefs": {"dedup_profile": "bogus"}}).status_code == 422
        r = c.put("/api/settings", json={"prefs": {"dedup_profile": "Conservative"}})
        assert r.status_code == 200 and r.json()["prefs"]["dedup_profile"] == "conservative"
        g = _group_of(c, ids["obs_a"])
        assert c.post(f"/api/duplicates/groups/{g['id']}/decision", json={"action": "accept"}).json()["status"] == "reviewed"
        reset = c.post(f"/api/duplicates/groups/{g['id']}/decision", json={"action": "reset"}).json()
        assert reset["status"] == "confirmed"
    with closing(connect(settings.db_path)) as conn:
        result = run_dedup(conn, NullJobContext(), get_settings())
        assert result["profile"] == "conservative"
        # Evidence is profile-specific: a profile change re-verifies duplicate pairs.
        assert result["pairs_reused"] < result["pairs"]
        status = conn.execute("""SELECT g.status FROM dup_groups g JOIN dup_members m ON m.group_id=g.id
                                 WHERE m.content_id=?""", (ids["obs_a"],)).fetchone()[0]
        assert status == "confirmed"
    assert _snapshot(src) == before
