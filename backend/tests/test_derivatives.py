"""Archival master vs derivative classification, project-asset protection and bulk review.

Regression fixtures: PNG master -> lossy WebP (same dims, inside a website project), PNG -> JPEG,
PNG -> smaller WebP, an edited variant, and a JPEG -> PNG conversion trap.
"""
from __future__ import annotations

import hashlib
import json
import os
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
from imagevault.jobs.context import NullJobContext
from imagevault.quality import context as qctx
from imagevault.scanner import pipeline
from imagevault.scanner.identity import source_snapshot


def _photo(seed, size=(900, 700)):
    rng = np.random.default_rng(seed)
    w, h = size
    base = np.zeros((h, w, 3), np.float32)
    t = np.linspace(0, 1, h)[:, None, None]
    base[:] = np.array([60, 110, 170]) * (1 - t) + np.array([230, 190, 120]) * t
    base += rng.normal(0, 4, base.shape)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y, s = (int(v) for v in (rng.integers(0, w - 20), rng.integers(0, h - 20), rng.integers(15, 140)))
        d.ellipse((x, y, x + s, y + int(s * 0.8)), fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return im.filter(ImageFilter.GaussianBlur(0.6))


def _snapshot(root):
    return {str(p): (hashlib.blake2b(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


@pytest.fixture
def lib(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)
    settings.ensure_dirs()
    init_db(settings.db_path)
    qctx.clear_caches()
    src = tmp_path / "Diamond"
    master = _photo(1)
    p = {}
    p["master"] = src / "Flat Web ready product images" / "upscaled" / "dress-upscale-2x.png"
    p["master"].parent.mkdir(parents=True)
    master.save(p["master"], "PNG")
    site = src / "DD Main Shopify Website" / "repo"
    (site / "assets").mkdir(parents=True)
    (site / "package.json").write_text('{"name": "shop"}')
    p["webp_site"] = site / "assets" / "Gallery Dress.webp"
    master.save(p["webp_site"], "WEBP", quality=80)                       # PNG -> lossy WebP, same dims, protected
    p["jpeg"] = src / "exports" / "dress.jpg"
    p["jpeg"].parent.mkdir(parents=True)
    master.save(p["jpeg"], "JPEG", quality=85)                           # PNG -> JPEG, same dims
    p["webp_small"] = src / "Social" / "dress-small.webp"
    p["webp_small"].parent.mkdir(parents=True)
    master.resize((450, 350), Image.LANCZOS).save(p["webp_small"], "WEBP", quality=75)  # smaller web copy
    edited = master.copy()
    ImageDraw.Draw(edited).rectangle((40, 40, 420, 160), fill=(250, 250, 250))
    p["edited"] = src / "Edits" / "dress-with-banner.png"
    p["edited"].parent.mkdir(parents=True)
    edited.save(p["edited"], "PNG")                                      # meaningful variant
    # Trap: camera JPEG original + PNG converted from it (lossless container, JPEG history)
    cam = _photo(7)
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "Canon", "EOS R6"
    exif[0x8769] = {0x9003: "2021:05:01 10:00:00"}
    p["camera"] = src / "DCIM" / "IMG_0001.JPG"
    p["camera"].parent.mkdir(parents=True)
    cam.save(p["camera"], "JPEG", quality=88, exif=exif)
    p["converted_png"] = src / "Converted" / "IMG_0001.png"
    p["converted_png"].parent.mkdir(parents=True)
    Image.open(p["camera"]).save(p["converted_png"], "PNG")
    with closing(connect(settings.db_path)) as conn:
        row, _ = _register_source(conn, str(src), None, False, settings.data_dir, [])
        conn.execute("UPDATE sources SET drive_type='ssd' WHERE id=?", (row["id"],))
        targets = source_snapshot(conn, None)
    before = _snapshot(src)
    ctx = NullJobContext(settings.db_path, {"sources": targets, "run_dedup": False})
    ctx.job_id = 1
    pipeline.run_scan(ctx)
    with closing(connect(settings.db_path)) as conn:
        run_dedup(conn, NullJobContext(), settings)
        ids = {k: conn.execute("SELECT content_id FROM files WHERE path=?", (str(v),)).fetchone()[0]
               for k, v in p.items()}
    try:
        yield settings, src, p, ids, before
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
    raise AssertionError(f"content {content_id} not in any visual group")


def test_png_master_beats_webp_and_jpeg_derivatives(lib):
    settings, src, p, ids, before = lib
    with _client() as c:
        g = _group_of(c, ids["master"])
        by = {m["content_id"]: m for m in g["members"]}
        assert g["recommended_content_id"] == ids["master"], g["recommendation"]
        assert g["status"] == "confirmed"
        assert by[ids["master"]]["classification"] == "archival_master"
        assert any("Lossless PNG" in r for r in by[ids["master"]]["classification_reasons"])
        # PNG -> lossy WebP at identical dimensions: web-optimized derivative, protected project asset
        w = by[ids["webp_site"]]
        assert w["classification"] == "web_optimized_derivative" and w["redundant"]
        assert w["protected"] and "package.json" in (w["protected_reason"] or "")
        # PNG -> JPEG at identical dimensions: compressed derivative
        assert by[ids["jpeg"]]["classification"] == "compressed_derivative"
        # smaller lossy WebP: web-optimized (resized) derivative
        assert by[ids["webp_small"]]["classification"] in ("web_optimized_derivative", "resized_derivative")
        # edited copy is never redundant
        if ids["edited"] in by:
            assert by[ids["edited"]]["classification"] == "meaningful_variant"
            assert not by[ids["edited"]]["redundant"]
    assert _snapshot(src) == before


def test_jpeg_to_png_conversion_does_not_become_master(lib):
    settings, src, p, ids, before = lib
    with _client() as c:
        g = _group_of(c, ids["camera"])
        by = {m["content_id"]: m for m in g["members"]}
        assert g["recommended_content_id"] == ids["camera"], g["recommendation"]
        png = by[ids["converted_png"]]
        assert png["classification"] != "archival_master"
    with closing(connect(settings.db_path)) as conn:
        q = json.loads(conn.execute("SELECT quality_json FROM contents WHERE id=?", (ids["converted_png"],)).fetchone()[0])
    assert q["details"]["blockiness"] >= qctx.BLOCKY_THRESHOLD


def test_bulk_review_preview_confirm_apply_export_undo(lib, tmp_path):
    settings, src, p, ids, before = lib
    with _client() as c:
        # protected assets excluded from bulk archive exclusion when requested
        strict = c.post("/api/duplicates/bulk-review/preview", json={"include_protected": False}).json()
        strict_ids = {e["content_id"] for g in strict["groups"] for e in g["exclude"]}
        assert ids["webp_site"] not in strict_ids and strict["skipped_protected"] >= 1
        # default: archive exclusion may include protected assets (their sources are untouched)
        pv = c.post("/api/duplicates/bulk-review/preview", json={}).json()
        excl = {e["content_id"] for g in pv["groups"] for e in g["exclude"]}
        assert {ids["webp_site"], ids["jpeg"]} <= excl
        assert ids["master"] not in excl and ids.get("edited") not in excl and ids["camera"] not in excl
        assert c.post("/api/duplicates/bulk-review/preview", json={"classes": ["meaningful_variant"]}).status_code == 422
        # explicit confirmation + matching token are required
        assert c.post("/api/duplicates/bulk-review/apply", json={"token": pv["token"]}).status_code == 400
        assert c.post("/api/duplicates/bulk-review/apply", json={"token": "0" * 32, "confirm": True}).status_code == 409
        res = c.post("/api/duplicates/bulk-review/apply", json={"token": pv["token"], "confirm": True}).json()
        assert res["items_excluded"] == pv["total_items"]
        # copy-only export honours the review: master + variant exported, derivatives not
        dest = tmp_path / "archive"
        plan = c.post("/api/exports/plan", json={"dest_root": str(dest), "dry_run": False}).json()
        assert "id" in plan, plan
        items = c.get(f"/api/exports/{plan['id']}/items?limit=500").json()["items"]
        planned = {i["content_id"] for i in items if i["status"] == "planned"}
        assert ids["master"] in planned and ids["jpeg"] not in planned and ids["webp_site"] not in planned
        # removal planning never lists protected project assets
        qp = c.post("/api/exports/quarantine-plan").json()
        listed = json.loads(Path(qp["manifest_path"]).read_text(encoding="utf-8"))["files"]
        assert not any("DD Main Shopify Website" in f["path"] for f in listed)
        assert qp["protected_skipped"] >= 1
        # undo restores the previous review state
        batch = c.get("/api/duplicates/bulk-review/batches").json()[0]["batch_id"]
        assert c.post("/api/duplicates/bulk-review/undo", json={"batch_id": batch}).json()["restored"] == res["groups_updated"]
        g = _group_of(c, ids["master"])
        assert g["status"] == "confirmed"
    assert _snapshot(src) == before


def test_blockiness_backfilled_for_previously_analyzed_contents(lib):
    """Contents analyzed before the metric existed get it during dedup (read-only)."""
    settings, src, p, ids, before = lib
    with closing(connect(settings.db_path)) as conn:
        for key in ("converted_png", "master"):
            q = json.loads(conn.execute("SELECT quality_json FROM contents WHERE id=?", (ids[key],)).fetchone()[0])
            q["details"].pop("blockiness", None)
            conn.execute("UPDATE contents SET quality_json=? WHERE id=?", (json.dumps(q), ids[key]))
        run_dedup(conn, NullJobContext(), settings)
        vals = {k: json.loads(conn.execute("SELECT quality_json FROM contents WHERE id=?", (ids[k],)).fetchone()[0])
                ["details"].get("blockiness") for k in ("converted_png", "master")}
        rec = conn.execute("""SELECT g.recommended_content_id FROM dup_groups g JOIN dup_members m ON m.group_id=g.id
                              WHERE g.kind='visual' AND m.content_id=?""", (ids["camera"],)).fetchone()[0]
    assert vals["converted_png"] >= qctx.BLOCKY_THRESHOLD > vals["master"]
    assert rec == ids["camera"]
    assert _snapshot(src) == before


def test_auto_decide_one_click(lib):
    """One-click auto-decide: AI best version per group, respects manual decisions unless asked, undoable."""
    settings, src, p, ids, before = lib
    with _client() as c:
        group = _group_of(c, ids["master"])
        auto = c.post("/api/duplicates/auto-decide/preview", json={}).json()
        dress = next(g for g in auto["groups"] if g["group_id"] == group["id"])
        excluded = {e["content_id"] for e in dress["exclude"]}
        assert dress["master_content_id"] == ids["master"]
        assert {ids["jpeg"], ids["webp_site"]} <= excluded
        assert ids["edited"] not in excluded and ids["edited"] in dress["keep_content_ids"]
        strict = c.post("/api/duplicates/auto-decide/preview", json={"mode": "one_per_group"}).json()
        dress_strict = next(g for g in strict["groups"] if g["group_id"] == group["id"])
        # v0.3.1: one-per-group keeps only the best copy, but a meaningful variant is never auto-excluded
        assert dress_strict["keep_content_ids"] == sorted([ids["master"], ids["edited"]])
        assert {ids["jpeg"], ids["webp_site"], ids["webp_small"]} <= {e["content_id"] for e in dress_strict["exclude"]}
        # a group marked "not duplicates" is left alone unless the user asks to replace decisions
        c.post(f"/api/duplicates/groups/{group['id']}/decision", json={"action": "dismiss"})
        kept = c.post("/api/duplicates/auto-decide/preview", json={}).json()
        assert all(g["group_id"] != group["id"] for g in kept["groups"]) and kept["skipped_decided_groups"] >= 1
        body = {"replace_decisions": True}
        pv = c.post("/api/duplicates/auto-decide/preview", json=body).json()
        assert any(g["group_id"] == group["id"] for g in pv["groups"])
        plan = {"plan_id": pv["plan_id"], "token": pv["token"]}
        assert c.post("/api/duplicates/auto-decide/apply", json=plan).status_code == 400
        assert c.post("/api/duplicates/auto-decide/apply", json=plan | {"token": "0" * 32, "confirm": True}).status_code == 409
        res = c.post("/api/duplicates/auto-decide/apply", json=plan | {"confirm": True}).json()
        assert res["items_excluded"] == pv["total_items"]
        g = _group_of(c, ids["master"])
        assert g["status"] == "reviewed"
        assert {m["content_id"] for m in g["members"] if m["user_keep"]} == set(dress["keep_content_ids"])
        # listed with the bulk-review batches and undoable
        batch = c.get("/api/duplicates/bulk-review/batches").json()[0]
        assert batch["batch_id"] == res["batch_id"] and batch["min_confidence"] is None
        assert c.post("/api/duplicates/bulk-review/undo", json={"batch_id": res["batch_id"]}).json()["restored"] >= 1
        assert _group_of(c, ids["master"])["status"] == "dismissed"
    assert _snapshot(src) == before
