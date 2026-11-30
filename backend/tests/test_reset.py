"""Full library reset: clears app data only; sources, export destinations and models survive."""
from pathlib import Path
import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from imagevault.api.deps import get_conn, settings_dep
from imagevault.api.routes import system
from imagevault.api.schemas import ExportRequest
from imagevault.config import get_settings, set_settings
from imagevault.dedup.engine import run_dedup
from imagevault.export.service import execute_export, plan_export
from imagevault.jobs.context import NullJobContext
from imagevault.maintenance import ResetOptions, ResetRefused, preview, reset_library
from imagevault.safety import reserved_export_roots
from test_dedup_pipeline import library  # noqa: F401
from test_export_service import _accept_confirmed, _make_junction, _snapshot


def _populate(conn, settings, tmp_path):
    run_dedup(conn, NullJobContext(), settings)
    _accept_confirmed(conn)
    conn.execute("INSERT INTO categories(name,kind,created_at) VALUES ('Holidays','custom','now')")
    conn.execute("INSERT INTO folder_overrides(path,action,created_at) VALUES ('C:\\x','exclude','now')")
    conn.execute("INSERT INTO settings(key,value_json) VALUES ('textemb:model:abc','[]')")   # model cache
    conn.execute("INSERT INTO settings(key,value_json) VALUES ('preferences','{\"prefs\":{\"dedup_profile\":\"aggressive\"}}')")
    dest = tmp_path / "archive"
    key = plan_export(conn, ExportRequest(dest_root=str(dest), layout="date", dry_run=False), settings)
    result = execute_export(conn, key, NullJobContext(), settings)
    assert result["state"] == "completed"
    return dest, Path(result["manifest_path"])


def test_reset_clears_library_data_but_never_sources_exports_or_models(library, tmp_path):
    conn, settings, source, expected, ids = library
    dest, manifest = _populate(conn, settings, tmp_path)
    sources_before, archive_before = _snapshot(source), _snapshot(dest)
    model_file = settings.models_dir / "hf" / "weights.bin"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"model")
    counts = preview(conn, settings)
    assert counts["images"] > 0 and counts["thumbnails"] > 0 and counts["exports"] == 1 and counts["manifests"] >= 1

    result = reset_library(conn, settings, ResetOptions())

    for table in ("sources", "files", "contents", "dup_groups", "dup_pairs", "exports", "export_items", "jobs",
                  "folder_overrides", "embeddings", "faces", "content_descriptions"):
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, table
    assert not conn.execute("SELECT 1 FROM categories WHERE kind='custom'").fetchone()
    assert conn.execute("SELECT count(*) FROM categories WHERE kind='builtin'").fetchone()[0] > 0   # re-seeded
    assert conn.execute("SELECT count(*) FROM rules WHERE builtin=1").fetchone()[0] > 0
    assert not list(settings.thumbs_dir.rglob("*.webp")) and result.thumbnails_deleted == counts["thumbnails"]
    keys = {r[0] for r in conn.execute("SELECT key FROM settings")}
    assert {"preferences", "textemb:model:abc", "reserved_export_roots"} <= keys
    # Never touched: source images, the exported archive, models; manifests kept by default.
    assert _snapshot(source) == sources_before and _snapshot(dest) == archive_before
    assert model_file.read_bytes() == b"model" and manifest.is_file()
    # The old archive stays excluded from future scans.
    assert reserved_export_roots(conn) == [str(dest)]
    # The backup holds the library as it was.
    with sqlite3.connect(result.backup_path) as backup:
        assert backup.execute("SELECT count(*) FROM contents").fetchone()[0] == counts["images"]
    assert Path(result.backup_path).parent == settings.data_dir / "backups"


def test_reset_options_drop_settings_manifests_and_export_memory(library, tmp_path):
    conn, settings, source, expected, ids = library
    dest, manifest = _populate(conn, settings, tmp_path)
    result = reset_library(conn, settings, ResetOptions(keep_settings=False, keep_manifests=False,
                                                        keep_export_folders=False, backup=False))
    keys = {r[0] for r in conn.execute("SELECT key FROM settings")}
    assert "preferences" not in keys and "reserved_export_roots" not in keys
    assert "textemb:model:abc" in keys                                  # model caches always survive
    assert not manifest.exists() and result.manifests_deleted >= 1 and result.backup_path is None
    assert reserved_export_roots(conn) == []
    assert dest.is_dir() and any(dest.rglob("*.jpg"))                   # the archive itself is untouched


def test_reset_refuses_while_a_job_is_active(library):
    conn, settings, *_ = library
    conn.execute("INSERT INTO jobs(kind,state,created_at) VALUES ('scan','running','now')")
    with pytest.raises(ResetRefused, match="running"):
        reset_library(conn, settings, ResetOptions(backup=False))
    assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] > 0


def test_reset_never_deletes_through_a_junction_in_the_thumbnail_folder(library, tmp_path):
    conn, settings, *_ = library
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "precious.webp"
    victim.write_bytes(b"not app data")
    _make_junction(settings.thumbs_dir / "zz", outside)
    reset_library(conn, settings, ResetOptions(backup=False))
    assert victim.read_bytes() == b"not app data"


def test_http_reset_requires_typed_confirmation(library, tmp_path):
    conn, settings, *_ = library
    app = FastAPI()
    app.include_router(system.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    saved = get_settings()
    set_settings(settings)
    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
            assert client.get("/api/system/reset-preview").json()["images"] > 0
            assert client.post("/api/system/reset", json={"confirm": "reset"}).status_code == 422
            assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] > 0
            settings.prefs.dedup_profile = "aggressive"
            response = client.post("/api/system/reset", json={"confirm": "RESET", "keep_settings": False,
                                                              "backup": False})
            assert response.status_code == 200, response.text
            assert response.json()["thumbnails_deleted"] > 0
            assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == 0
            assert get_settings().prefs.dedup_profile == "balanced"      # defaults restored
            assert client.get("/api/system/reset-preview").json()["images"] == 0
    finally:
        set_settings(saved)


def test_reset_deletes_only_app_generated_files(library, tmp_path):
    conn, settings, *_ = library
    shard = next(p for p in settings.thumbs_dir.iterdir() if p.is_dir())
    foreign = shard / "holiday.webp"
    foreign.write_bytes(b"not a thumbnail the app made")
    leftover = shard / "tmpab12cd.tmp"
    leftover.write_bytes(b"interrupted thumbnail write")
    note = settings.manifests_dir / "notes.json"
    note.write_text("{}")
    reset_library(conn, settings, ResetOptions(backup=False, keep_manifests=False))
    assert foreign.exists() and note.exists()          # unknown names are never deleted
    assert not leftover.exists()                      # interrupted app writes are cleaned up
    assert all(p == foreign for p in settings.thumbs_dir.rglob("*.webp"))
