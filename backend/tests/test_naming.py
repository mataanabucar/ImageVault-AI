"""Intelligent file naming for consolidation: templates, Windows rules, AI fallbacks, manual
overrides, collisions and checksum-verified renamed exports. Sources are never renamed."""
from pathlib import Path
import json
import os

from blake3 import blake3
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from imagevault.api.deps import get_conn, settings_dep
from imagevault.api.routes import exports, naming
from imagevault.api.schemas import ExportRequest, ImageQuery, NamingItemPatch, NamingOptions
from imagevault.config import get_settings, set_settings
from imagevault.dedup.engine import run_dedup
from imagevault.export.service import executable_export, execute_export, plan_export
from imagevault.jobs.context import NullJobContext
from imagevault.naming import describe, service
from imagevault.naming.templates import (NameParts, TemplateError, finalize_stem, length_budget, render,
                                         render_fitting, split_manual, validate_template)
from test_dedup_pipeline import library  # noqa: F401
from test_export_service import _accept_confirmed, _snapshot


# ----------------------------------------------------------------------------- pure template rules
def test_render_collapses_missing_fields_and_applies_separator_and_case():
    parts = NameParts(date="", category="Travel", description="Dog playing on the Beach", original_name="IMG_0042")
    assert render("{date} {category} {description}", parts, sep="-", case="lower") == "travel-dog-playing-on-the-beach"
    assert render("{date}_{description}", parts, sep="_", case="title") == "Dog_Playing_On_The_Beach"
    assert render("{description} ({original_name})", parts, sep=" ", case="sentence") == "Dog playing on the beach (IMG_0042)"
    parts.date = "2023-07-14"
    assert render("{date} {description}", parts, sep="-", case="lower").startswith("2023-07-14-dog")


def test_invalid_characters_and_reserved_names_are_made_windows_safe():
    parts = NameParts(description='a:b*c?"d<e>f|g/h\\i\x01j')
    stem = render("{description}", parts, sep="-", case="lower")
    assert not set('<>:"/\\|?*') & set(stem) and "\x01" not in stem
    assert finalize_stem("CON", "-") == "_CON"
    assert finalize_stem("nul.backup", "-") == "_nul.backup"
    assert finalize_stem("  trailing dots...  ", "-") == "trailing dots"
    assert finalize_stem("...", "-") == ""
    with pytest.raises(TemplateError):
        validate_template("{year}/{description}")         # folders belong to the layout
    with pytest.raises(TemplateError):
        validate_template("{location} {description}")      # unknown field
    with pytest.raises(TemplateError):
        validate_template("plain text")


def test_long_names_fit_the_budget_by_dropping_description_words_first():
    parts = NameParts(date="2023-07-14", description=" ".join(["word"] * 60), sequence="007")
    stem = render_fitting("{date} {description} {sequence}", parts, sep="-", case="lower", budget=40)
    assert len(stem) <= 40 and stem.startswith("2023-07-14-word") and stem.endswith("-007")
    folder = "C:\\" + "\\".join(["deep-folder-name"] * 13)
    assert length_budget(folder, ".jpg", 80) < 80
    assert len(folder) + 1 + length_budget(folder, ".jpg", 80) + 15 + len(".jpg") <= 259


def test_manual_names_keep_the_original_extension():
    assert split_manual("Holiday at sea.JPG", ".jpg") == "Holiday at sea"
    assert split_manual("Holiday 2.0", ".jpg") == "Holiday 2.0"
    with pytest.raises(TemplateError):
        split_manual("Holiday.png", ".jpg")


# ----------------------------------------------------------------------------- caption guard
@pytest.mark.parametrize("caption,ocr,expected", [
    ("A woman in a pink bikini posing for a picture.", None, "woman in pink bikini"),
    ("A shirt and a headband are shown on a white background.", None, "shirt and headband on white background"),
    ("Taylor Swift performing on stage in New York in 2019", None, "performing on stage"),
    ("A man holding a Nike shoe at the Eiffel Tower", None, "man holding shoe"),
    ("a purple and blue tie dye t - shirt with flowers on it", None, "purple and blue tie dye t-shirt with flowers"),
    ('The image shows a poster with the words "diamond dyes"', "Diamond Dyes", "poster with words diamond dyes"),
    ("Two dogs playing in the snow on Christmas Day", None, "two dogs playing in snow"),
])
def test_captions_never_add_unsupported_names_brands_places_or_dates(caption, ocr, expected):
    assert describe.clean_caption(caption, ocr, 8) == expected


def test_fast_description_uses_concepts_then_categories_then_nothing():
    assert describe.fast_description([("dog", .5), ("beach", .3)], ["Animals"], None, 6) == "dog beach"
    assert describe.fast_description([], ["Nature"], None, 6) == "nature"
    assert describe.fast_description([], [], 3, 6) == "group of people"
    assert describe.fast_description([], [], None, 6) == ""


# ----------------------------------------------------------------------------- engine helpers
def _plan(conn, settings, dest, **naming):
    options = NamingOptions(enabled=True, **naming) if naming is not None else None
    return plan_export(conn, ExportRequest(dest_root=str(dest), layout="date", dry_run=False, naming=options), settings)


def _items(conn, export_id):
    return {row["src_path"]: row for row in conn.execute(
        "SELECT * FROM export_items WHERE export_id=? AND status='planned' ORDER BY id", (export_id,))}


@pytest.fixture
def fake_florence(monkeypatch):
    calls = {"caption": 0, "ocr": 0, "load": 0}

    def load():
        calls["load"] += 1
    def captions(images):
        calls["caption"] += len(images)
        return ["A photo of a scenic mountain lake at sunset in Switzerland" for _ in images]
    def ocr(images):
        calls["ocr"] += len(images)
        return ["" for _ in images]
    monkeypatch.setattr(describe, "florence", load)
    monkeypatch.setattr(describe, "caption_images", captions)
    monkeypatch.setattr(describe, "ocr_images", ocr)
    return calls


def test_duplicate_generated_names_get_deterministic_suffixes(library, tmp_path, fake_florence):
    conn, settings, source, expected, ids = library
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="description")
    service.generate(conn, NullJobContext(), key, settings=settings)
    paths = [r["dest_path"] for r in _items(conn, key).values()]
    assert len({p.casefold() for p in paths}) == len(paths)            # never two copies at one path
    names = [Path(p).name for p in paths]
    assert "scenic-mountain-lake-at-sunset.jpg" in names                 # 'Switzerland' unsupported: dropped
    assert "scenic-mountain-lake-at-sunset-1.jpg" in names
    first = service.list_items(conn, key)["items"]
    service.apply_names(conn, key)
    assert [i.dest_name for i in service.list_items(conn, key)["items"]] == [i.dest_name for i in first]
    summary = service.summary(conn, key)
    assert summary.collisions == sum(i.collision for i in service.list_items(conn, key, limit=500)["items"])
    assert conn.execute("SELECT conflicts FROM exports WHERE id=?", (key,)).fetchone()[0] == summary.collisions > 0
    service.save_options(conn, key, NamingOptions(enabled=True, mode="detailed", template="description",
                                                  collision_suffix="hash"))
    hashed = [i.dest_name for i in service.list_items(conn, key)["items"] if i.collision]
    assert hashed and all(len(Path(n).stem.rsplit("-", 1)[1]) == 8 for n in hashed)


def test_missing_metadata_collapses_fields_and_existing_files_are_never_targets(library, tmp_path, fake_florence):
    conn, settings, source, expected, ids = library
    dest = tmp_path / "out"
    key = _plan(conn, settings, dest, mode="detailed", template="date_category_description")
    service.generate(conn, NullJobContext(), key, settings=settings)
    items = _items(conn, key)
    no_date = [r for r in items.values() if not conn.execute(
        "SELECT capture_time FROM contents WHERE id=?", (r["content_id"],)).fetchone()[0]]
    assert no_date and all(Path(r["dest_path"]).name.startswith("scenic-mountain") for r in no_date)
    dated = [r for r in items.values() if r not in no_date]
    assert dated and all(Path(r["dest_path"]).name[:4].isdigit() for r in dated)
    # A file that already exists at the destination is never planned over.
    taken = Path(next(iter(items.values()))["dest_path"])
    taken.parent.mkdir(parents=True, exist_ok=True)
    taken.write_bytes(b"pre-existing")
    service.apply_names(conn, key)
    assert all(Path(r["dest_path"]) != taken for r in _items(conn, key).values())


def test_unsupported_images_and_ai_failures_fall_back_without_failing(library, tmp_path, monkeypatch):
    conn, settings, source, expected, ids = library
    victim = ids["Pictures/original.jpg"]
    thumb = settings.data_dir / conn.execute("SELECT thumb_path FROM contents WHERE id=?", (victim,)).fetchone()[0]
    thumb.write_bytes(b"not an image")                                  # unreadable / unsupported thumbnail

    monkeypatch.setattr(describe, "florence", lambda: None)
    def flaky(images):
        if len(images) > 1:
            raise RuntimeError("batch failed")
        if images[0].size[0] % 2:                                        # some single images fail too
            raise RuntimeError("caption failed")
        return ["a red bicycle"]
    monkeypatch.setattr(describe, "caption_images", flaky)
    monkeypatch.setattr(describe, "ocr_images", lambda images: [""] * len(images))
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="description")
    ctx = NullJobContext()
    stats = service.generate(conn, ctx, key, settings=settings)
    assert stats["state"] == "completed" and stats["failed"] >= 1 and stats["generated"] >= 1
    item = next(r for r in _items(conn, key).values() if r["content_id"] == victim)
    assert item["name_source"] in {"fallback", "original"}
    assert Path(item["dest_path"]).suffix == ".jpg"
    sources = {r["name_source"] for r in _items(conn, key).values()}
    assert "generated" in sources and "fallback" in sources

    # The caption model cannot load at all: every image keeps a usable name.
    def broken():
        raise OSError("model weights unavailable offline")
    monkeypatch.setattr(describe, "florence", broken)
    stats = service.generate(conn, NullJobContext(), key, force=True, settings=settings)
    assert stats["state"] == "completed" and "unavailable" in stats["model_error"]
    for row in _items(conn, key).values():
        assert row["name_source"] in {"fallback", "original"} and Path(row["dest_path"]).suffix == Path(row["src_path"]).suffix


def test_manual_overrides_win_survive_regeneration_and_restore(library, tmp_path, fake_florence):
    conn, settings, source, expected, ids = library
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="description")
    service.generate(conn, NullJobContext(), key, settings=settings)
    items = service.list_items(conn, key)["items"]
    later = items[-1]
    taken_by_first = items[0].dest_name
    ext = Path(later.src_path).suffix
    edited = service.set_item_name(conn, key, later.id, NamingItemPatch(mode="manual", name='Bad:name?"'))
    assert edited.name_source == "manual" and edited.dest_name == "Bad_name" + ext
    claim = service.set_item_name(conn, key, later.id, NamingItemPatch(mode="manual", name=taken_by_first))
    assert claim.dest_name == taken_by_first and not claim.collision    # manual names claim theirs first
    assert service.item_view(conn, key, items[0].id).dest_name != taken_by_first
    with pytest.raises(service.NamingError):
        service.set_item_name(conn, key, later.id, NamingItemPatch(mode="manual", name="photo.png"))
    with pytest.raises(service.NamingError):
        service.set_item_name(conn, key, later.id, NamingItemPatch(mode="manual", name="  ...  "))
    service.generate(conn, NullJobContext(), key, force=True, settings=settings)          # bulk regeneration keeps manual names
    assert service.item_view(conn, key, later.id).dest_name == taken_by_first
    original = service.set_item_name(conn, key, items[1].id, NamingItemPatch(mode="original"))
    assert original.dest_name == original.base_name
    service.restore_originals(conn, key)
    for item in service.list_items(conn, key)["items"]:
        assert item.dest_name == item.base_name and item.name_mode == "auto" and item.name_source == "original"
    assert service.summary(conn, key).naming.enabled is False


def test_descriptions_are_cached_per_content_and_only_unique_exports_are_described(library, tmp_path, fake_florence):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    _accept_confirmed(conn)
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="description")
    service.generate(conn, NullJobContext(), key, settings=settings)
    planned = {r["content_id"] for r in _items(conn, key).values()}
    described = {r[0] for r in conn.execute("SELECT content_id FROM content_descriptions WHERE generator=?",
                                            (describe.DETAILED_GENERATOR,))}
    omitted = {ids[p] for p in expected["duplicates"]}
    assert described == planned and not described & omitted
    assert fake_florence["caption"] == len(planned)
    second = _plan(conn, settings, tmp_path / "again", mode="detailed", template="description")
    stats = service.generate(conn, NullJobContext(), second, settings=settings)
    assert stats["cached"] == len(planned) and fake_florence["caption"] == len(planned)
    stats = service.generate(conn, NullJobContext(), second, force=True, settings=settings)
    assert stats["cached"] == 0 and fake_florence["caption"] == 2 * len(planned)


def test_fast_mode_reuses_stored_embeddings_without_loading_models(library, tmp_path, monkeypatch):
    conn, settings, source, expected, ids = library
    from imagevault.ai import service as ai
    monkeypatch.setattr(ai, "embed_texts", lambda *_: pytest.fail("fast mode must use cached concept vectors"))
    monkeypatch.setattr(describe, "florence", lambda: pytest.fail("fast mode never loads the caption model"))
    dim = 8
    vocab = np.zeros((len(describe.CONCEPTS), dim), np.float32)
    dog, beach = describe.CONCEPTS.index("dog"), describe.CONCEPTS.index("beach")
    vocab[dog, 0] = vocab[beach, 1] = 1.0
    ai._cache_put(conn, describe.vocabulary_key(), [ai._vec_to_b64(v) for v in vocab])
    ai._cache_put(conn, f"logit:{ai.SIGLIP_ID}", [10.0, 0.0])
    image = np.array([0.72, 0.69, 0, 0, 0, 0, 0, 0], np.float16)
    for content in ids.values():
        conn.execute("INSERT OR IGNORE INTO embeddings(content_id,model,dim,vector,created_at) VALUES (?,?,?,?,'now')",
                     (content, ai.SIGLIP_ID, dim, image.tobytes()))
    key = _plan(conn, settings, tmp_path / "out", mode="fast", template="description")
    stats = service.generate(conn, NullJobContext(), key, settings=settings)
    assert stats["concepts"] is True
    names = [Path(r["dest_path"]).name for r in _items(conn, key).values()]
    assert any(n.startswith("dog-beach") for n in names)


def test_disabled_naming_keeps_original_names_exactly(library, tmp_path):
    conn, settings, source, expected, ids = library
    plain = plan_export(conn, ExportRequest(dest_root=str(tmp_path / "a"), layout="date"), settings)
    off = plan_export(conn, ExportRequest(dest_root=str(tmp_path / "b"), layout="date",
                                          naming=NamingOptions(enabled=False)), settings)
    a = [Path(r["dest_path"]).name for r in _items(conn, plain).values()]
    b = [Path(r["dest_path"]).name for r in _items(conn, off).values()]
    assert a == b and all(r["name_source"] == "original" for r in _items(conn, off).values())


def test_renamed_export_is_checksum_verified_and_manifest_keeps_all_names(library, tmp_path, fake_florence):
    conn, settings, source, expected, ids = library
    before = _snapshot(source)
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="date_description", case="title",
                separator="_")
    service.generate(conn, NullJobContext(), key, settings=settings)
    manual = next(iter(_items(conn, key).values()))
    service.set_item_name(conn, key, manual["id"], NamingItemPatch(mode="manual", name="Family Album Cover"))
    result = execute_export(conn, key, NullJobContext(), settings)
    assert result["state"] == "completed" and result["files_verified"] == result["files_planned"] > 0
    assert _snapshot(source) == before                                  # sources never renamed or modified
    journal = [json.loads(line) for line in Path(result["manifest_path"]).read_text(encoding="utf-8").splitlines()]
    verified = {e["src_path"]: e for e in journal if e["event"] == "verified"}
    for row in conn.execute("SELECT * FROM export_items WHERE export_id=? AND status='verified'", (key,)):
        dest, src = Path(row["dest_path"]), Path(row["src_path"])
        assert blake3(dest.read_bytes()).hexdigest() == before[src][0] == row["blake3"]
        assert dest.suffix == src.suffix
        event = verified[str(src)]
        assert event["original_name"] == src.name and Path(event["dest_path"]) == dest
        assert event["name_source"] == row["name_source"]
        if row["name_source"] in {"generated", "manual", "fallback"}:
            assert event["generated_name"] == row["desired_name"]
    assert Path(verified[manual["src_path"]]["dest_path"]).name == "Family Album Cover" + Path(manual["src_path"]).suffix
    assert any("_Scenic_Mountain" in Path(e["dest_path"]).name for e in verified.values())
    with pytest.raises(service.NamingBusy):
        service.save_options(conn, key, NamingOptions(enabled=True))       # names are frozen once copied


def test_execution_waits_for_a_running_naming_job(library, tmp_path):
    conn, settings, source, expected, ids = library
    key = _plan(conn, settings, tmp_path / "out")
    job = conn.execute("INSERT INTO jobs(kind,state,created_at) VALUES ('naming','running','now')").lastrowid
    conn.execute("UPDATE exports SET naming_stats_json=? WHERE id=?", (json.dumps({"job_id": job}), key))
    with pytest.raises(ValueError, match="Filename generation"):
        executable_export(conn, key)
    with pytest.raises(service.NamingBusy):
        service.save_options(conn, key, NamingOptions(enabled=True, template="description"))
    conn.execute("UPDATE jobs SET state='completed' WHERE id=?", (job,))
    assert executable_export(conn, key)["id"] == key


def test_http_naming_workflow(library, tmp_path, fake_florence):
    from imagevault.jobs.runner import get_runner, stop_runner
    from time import monotonic, sleep

    conn, settings, source, expected, ids = library
    app = FastAPI()
    app.include_router(exports.router, prefix="/api")
    app.include_router(naming.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    saved = get_settings()
    set_settings(settings)
    runner = get_runner()
    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
            plan = client.post("/api/exports/plan", json={"dest_root": str(tmp_path / "out"), "layout": "date",
                                                          "naming": {"enabled": True, "mode": "detailed",
                                                                     "template": "description"}})
            assert plan.status_code == 200, plan.text
            key = plan.json()["id"]
            assert plan.json()["naming"]["mode"] == "detailed"
            assert client.get(f"/api/exports/{key}/naming").json()["pending"] > 0
            bad = client.put(f"/api/exports/{key}/naming", json={"enabled": True, "template": "custom",
                                                                 "custom_template": "{year}/{description}"})
            assert bad.status_code == 422
            job = client.post(f"/api/exports/{key}/naming/generate", json={})
            assert job.status_code == 200, job.text
            deadline = monotonic() + 20
            while conn.execute("SELECT state FROM jobs WHERE id=?", (job.json()["id"],)).fetchone()[0] not in {"completed", "failed"}:
                assert monotonic() < deadline
                sleep(0.05)
            summary = client.get(f"/api/exports/{key}/naming").json()
            assert summary["stats"]["state"] == "completed" and summary["generated"] > 0 and summary["pending"] == 0
            listing = client.get(f"/api/exports/{key}/naming/items?filter=collisions").json()
            assert listing["total"] == summary["collisions"] > 0
            item = listing["items"][0]
            patched = client.patch(f"/api/exports/{key}/naming/items/{item['id']}", json={"mode": "manual", "name": "Kept by hand"})
            assert patched.status_code == 200 and patched.json()["dest_name"].startswith("Kept by hand")
            custom = client.put(f"/api/exports/{key}/naming", json={"enabled": True, "mode": "detailed", "template": "custom",
                                                                    "custom_template": "{short_hash}_{description}"})
            assert custom.status_code == 200, custom.text
            assert client.post(f"/api/exports/{key}/naming/restore").json()["generated"] == 0
    finally:
        stop_runner(runner)
        set_settings(saved)


# ----------------------------------------------------------------------------- real model (optional)
def _florence_cached():
    try:
        import torch
    except ImportError:
        return False
    hub = get_settings().models_dir / "hf" / "hub" / "models--florence-community--Florence-2-base"
    return torch.cuda.is_available() and hub.is_dir()


@pytest.mark.skipif(not _florence_cached(), reason="Florence-2 weights not cached or no CUDA")
def test_real_florence_caption_on_gpu(library, monkeypatch):
    conn, settings, source, expected, ids = library
    from PIL import Image
    from imagevault.ai.models import manager
    monkeypatch.setenv("HF_HOME", str(get_settings().models_dir / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    thumbs = [settings.data_dir / r[0] for r in conn.execute("SELECT thumb_path FROM contents LIMIT 3")]
    images = [Image.open(p).convert("RGB") for p in thumbs]
    try:
        captions = describe.caption_images(images)
    finally:
        manager().unload("florence2")
    assert len(captions) == 3 and all(isinstance(c, str) and c.strip() for c in captions)
    assert all(describe.clean_caption(c, None, 6) for c in captions)


@pytest.mark.skipif(not _florence_cached(), reason="Florence-2 weights not cached or no CUDA")
def test_real_detailed_naming_end_to_end(library, tmp_path, monkeypatch):
    conn, settings, source, expected, ids = library
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    before = _snapshot(source)
    key = _plan(conn, settings, tmp_path / "out", mode="detailed", template="date_description")
    stats = service.generate(conn, NullJobContext(), key, settings=settings)
    assert stats["state"] == "completed" and stats["generated"] > 0 and stats["device"] in {"cuda", "cpu"}
    rows = list(_items(conn, key).values())
    assert len({r["dest_path"].casefold() for r in rows}) == len(rows)
    assert sum(r["name_source"] == "generated" for r in rows) >= len(rows) // 2
    result = execute_export(conn, key, NullJobContext(), settings)
    assert result["state"] == "completed" and result["files_verified"] == len(rows)
    for row in rows:
        dest = Path(conn.execute("SELECT dest_path FROM export_items WHERE id=?", (row["id"],)).fetchone()[0])
        assert blake3(dest.read_bytes()).hexdigest() == row["blake3"] and dest.suffix == Path(row["src_path"]).suffix
    assert _snapshot(source) == before
    print("\n" + "\n".join(f"{Path(r['src_path']).name:28} -> {Path(r['dest_path']).name}" for r in rows))


def test_thousands_of_identical_names_resolve_linearly_and_deterministically(tmp_path):
    import time
    from imagevault.db.database import connect, init_db
    db = tmp_path / "n.db"
    init_db(db)
    conn = connect(db)
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS ws_naming_names(path TEXT PRIMARY KEY) WITHOUT ROWID")
    options = NamingOptions(enabled=True)
    wanted = tmp_path / "out" / "same-name.jpg"
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "same-name-3.jpg").write_bytes(b"on disk")          # an existing file is skipped
    started = time.perf_counter()
    hints, names = {}, []
    for _ in range(3000):
        final, _collided = service._free_name(conn, wanted, "ab" * 32, options, hints)
        conn.execute("INSERT INTO ws_naming_names VALUES (?)", (service._key(final),))
        names.append(final.name)
    assert time.perf_counter() - started < 10
    assert names[:5] == ["same-name.jpg", "same-name-1.jpg", "same-name-2.jpg", "same-name-4.jpg", "same-name-5.jpg"]
    assert len(set(names)) == 3000
