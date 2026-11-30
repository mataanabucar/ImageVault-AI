from contextlib import closing, contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagevault import safety
from imagevault.api.app import create_app
from imagevault.api.routes import sources
from imagevault.api.routes.images import items_for_content_ids
from imagevault.api.schemas import ImageItem, ImageQuery
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import NullJobContext
from imagevault.scanner import pipeline
from imagevault.scanner import discovery
from imagevault.scanner.identity import directory_identity, source_snapshot
from imagevault.scanner.volumes import VolumeInfo


@pytest.fixture
def library(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)
    try:
        yield settings
    finally:
        set_settings(previous)


def _scan(settings, job_id, *source_ids):
    with closing(connect(settings.db_path)) as conn:
        targets = source_snapshot(conn, source_ids)
    ctx = NullJobContext(settings.db_path, {"sources": targets, "run_dedup": False})
    ctx.job_id = job_id
    pipeline.run_scan(ctx)
    return ctx


def test_overlap_rejected_for_single_and_batch(tmp_path, library):
    parent = tmp_path / "Photos"
    child = parent / "2024"
    child.mkdir(parents=True)
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
        response = client.post("/api/sources", json={"path": str(parent), "label": "Archive"})
        assert response.json()["label"] == "Archive"
        response = client.post("/api/sources", json={"path": str(child)})
        assert response.status_code == 409
        assert response.json()["detail"] == f"already covered by {parent}"
        result = client.post("/api/sources/batch", json={"paths": [str(parent), str(child)]}).json()
        assert result == {
            "added": [], "absorbed": [], "rejected": [
                {"path": str(path), "reason": f"already covered by {parent}"} for path in (parent, child)
            ],
        }


def test_registration_rejects_alias_overlaps_and_unverified_identity(tmp_path, library, monkeypatch):
    original = tmp_path / "Original"
    alias = tmp_path / "Alias"
    denied = tmp_path / "Denied"
    for path in (original / "nested", alias / "nested", denied):
        path.mkdir(parents=True)
    real_pin = sources.pin_chain

    @contextmanager
    def pin(path):
        if safety.norm(path) == safety.norm(denied):
            raise PermissionError("Identity is unavailable")
        with real_pin(path) as chain:
            if str(alias) in chain:
                chain[str(alias)] = directory_identity(original)
            yield chain

    monkeypatch.setattr(sources, "pin_chain", pin)

    def identify(path):
        if safety.norm(path) == safety.norm(alias):
            return directory_identity(original)
        return directory_identity(path)

    monkeypatch.setattr(discovery, "directory_identity", identify)
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client, closing(connect(library.db_path)) as conn:
        conn.execute("INSERT INTO exports(dest_root,layout,state,created_at) VALUES (?,?,?,?)",
                     (str(alias), "original", "completed", utcnow()))
        response = client.post("/api/sources", json={"path": str(original / "nested")})
        assert response.status_code == 409 and "overlaps export destination" in response.json()["detail"]
        conn.execute("DELETE FROM exports")
        response = client.post("/api/sources", json={"path": str(original)})
        assert response.status_code == 200
        response = client.post("/api/sources", json={"path": str(alias / "nested")})
        assert response.status_code == 409 and "already covered" in response.json()["detail"]
        response = client.post("/api/sources", json={"path": str(denied)})
        assert response.status_code == 409 and "Cannot verify directory identity" in response.json()["detail"]


def test_batch_add_mixed_paths_and_drive_confirmation(tmp_path, library, monkeypatch):
    folders = [tmp_path / "Camera", tmp_path / "Scans"]
    for folder in folders:
        folder.mkdir()
    root = str(Path(tmp_path.anchor))
    validate = sources._validate_directory
    monkeypatch.setattr(sources, "_validate_directory", lambda path: root if path == root else validate(path))
    monkeypatch.setattr(sources, "_online", lambda path: True)
    monkeypatch.setattr(sources, "volume_info", lambda path: VolumeInfo("X:", "Photos", "DEADBEEF", "removable"))

    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
        missing = str(tmp_path / "missing")
        result = client.post("/api/sources/batch", json={"paths": [
            str(folders[0]), missing, root, str(folders[1]),
        ]}).json()
        assert result["absorbed"] == []
        assert result["rejected"] == [
            {"path": missing, "reason": "Directory not found"},
            {"path": root, "reason": "drive root requires confirmation"},
        ]
        assert [source["label"] for source in result["added"]] == ["Camera", "Scans"]
        added_ids = [source["id"] for source in result["added"]]
        for source in result["added"]:
            assert (source["drive_letter"], source["volume_label"], source["volume_serial"],
                    source["drive_type"]) == ("X:", "Photos", "DEADBEEF", "removable")
        response = client.post("/api/sources", json={"path": root})
        assert response.status_code == 409
        assert response.json()["detail"] == "drive root requires confirmation"
        result = client.post("/api/sources/batch", json={"paths": [root], "confirm_drive": True}).json()
        drive, = result["added"]
        assert drive["kind"] == "drive"
        assert result["rejected"] == []
        assert result["absorbed"] == [
            {"child_id": child_id, "into_id": drive["id"]} for child_id in added_ids
        ]


def test_parent_absorbs_files_without_rehashing(tmp_path, library, monkeypatch):
    parent = tmp_path / "Archive"
    child = parent / "2024"
    blocked = child / "Private"
    blocked.mkdir(parents=True)
    photo = child / "photo.png"
    Image.new("RGB", (64, 48), "blue").save(photo)
    Image.new("RGB", (64, 48), "red").save(blocked / "private.png")
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client, closing(connect(library.db_path)) as conn:
        child_id = client.post("/api/sources", json={"path": str(child)}).json()["id"]
        response = client.post("/api/overrides", json={"path": str(blocked), "action": "exclude"})
        assert response.status_code == 200
        assert _scan(library, 1, child_id).errors == []
        contents = [dict(row) for row in conn.execute("SELECT * FROM contents")]
        assert len(contents) == 1
        original_file = dict(conn.execute("SELECT * FROM files").fetchone())

        def unexpected_hash(*args, **kwargs):
            pytest.fail("An unchanged file was rehashed")

        monkeypatch.setattr(pipeline, "blake3", unexpected_hash)
        result = client.post("/api/sources/batch", json={"paths": [str(parent)]}).json()
        source, = result["added"]
        assert source["file_count"] == 1
        assert source["total_bytes"] == photo.stat().st_size
        parent_id = source["id"]
        assert result["absorbed"] == [{"child_id": child_id, "into_id": parent_id}]
        assert [source["id"] for source in client.get("/api/sources").json()] == [parent_id]
        assert dict(conn.execute("SELECT * FROM files").fetchone()) == dict(
            original_file, source_id=parent_id, rel_path=str(photo.relative_to(parent)),
        )
        assert tuple(conn.execute("SELECT source_id,path FROM excluded_dirs").fetchone()) == (parent_id, str(blocked))
        assert client.get("/api/overrides").json()[0]["path"] == str(blocked)
        assert _scan(library, 2, parent_id).errors == []
        assert [dict(row) for row in conn.execute("SELECT * FROM contents")] == contents
        assert [row[0] for row in conn.execute("SELECT path FROM files")] == [str(photo)]


def test_legacy_sources_migration_and_native_router(library, tmp_path, monkeypatch):
    from imagevault import native_dialog

    init_db(library.db_path)
    with closing(connect(library.db_path)) as conn:
        conn.execute("ALTER TABLE sources DROP COLUMN drive_letter")
        conn.execute("ALTER TABLE sources DROP COLUMN volume_label")
        conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(tmp_path), utcnow()))
    monkeypatch.setattr(native_dialog, "pick_folders", lambda multiple, initial: [str(tmp_path)])
    for _ in range(2):
        with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
            source, = client.get("/api/sources").json()
            assert source["path"] == str(tmp_path)
            assert source["drive_letter"] is None and source["volume_label"] is None
            assert client.post("/api/fs/pick-folders", json={}).json() == {
                "paths": [str(tmp_path)], "cancelled": False,
            }


def test_scan_selection_and_volume_remap(tmp_path, library, monkeypatch):
    original = tmp_path / "Original"
    other = tmp_path / "Other"
    for folder in (original, other):
        folder.mkdir()
        Image.new("RGB", (64, 48), "blue").save(folder / "photo.png")
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client, closing(connect(library.db_path)) as conn:
        selected, untouched = client.post("/api/sources/batch", json={
            "paths": [str(original), str(other)],
        }).json()["added"]
        assert _scan(library, 0).errors == []
        assert conn.execute("SELECT count(*) FROM files").fetchone()[0] == 0
        assert _scan(library, 1, selected["id"]).errors == []
        assert [row[0] for row in conn.execute("SELECT source_id FROM files")] == [selected["id"]]
        conn.execute("UPDATE sources SET volume_serial=? WHERE id=?", ("DEADBEEF", selected["id"]))
        monkeypatch.setattr(pipeline, "_source_state", lambda path: "offline")
        monkeypatch.setattr(pipeline, "remapped_paths", lambda path, serial: [str(other)])
        ctx = _scan(library, 2, selected["id"])
        assert ctx.errors == [
            (str(original), "discovery", f"Source is offline: matching volume serial mounted at {other}"),
        ]
        assert [tuple(row) for row in conn.execute("SELECT id,path,status FROM sources ORDER BY id")] == [
            (selected["id"], str(original), "offline"), (untouched["id"], str(other), "idle"),
        ]
        assert [row[0] for row in conn.execute("SELECT path FROM files")] == [str(original / "photo.png")]


def test_image_queries_apply_semantic_hits_and_filters(tmp_path, library, monkeypatch):
    from imagevault.ai import service

    folder = tmp_path / "Photos"
    folder.mkdir()
    for name, color in (("alpha", "red"), ("beta", "blue"), ("gamma", "green")):
        Image.new("RGB", (64, 48), color).save(folder / f"{name}.png")
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client, closing(connect(library.db_path)) as conn:
        source = client.post("/api/sources", json={"path": str(folder)}).json()
        assert _scan(library, 1, source["id"]).errors == []
        ids = dict(conn.execute("SELECT name,content_id FROM files"))
        alpha, beta, gamma = (ids[f"{name}.png"] for name in ("alpha", "beta", "gamma"))
        hits = [(beta, 0.7), (gamma, 0.4), (alpha, 0.9)]
        result = items_for_content_ids(conn, hits, ImageQuery(text="a", offset=1), limit=1)
        assert result["total"] == 3
        item, = result["items"]
        assert isinstance(item, ImageItem)
        assert (item.content_id, item.semantic_score) == (gamma, 0.4)

        monkeypatch.setattr(service, "search_text", lambda conn, text, *, limit: hits[:2])
        monkeypatch.setattr(service, "search_similar_content", lambda conn, cid, *, limit: [(alpha, 0.8), (beta, 0.6)])
        result = client.post("/api/images/query", json={"semantic": "blue", "sort": "name_asc"}).json()
        assert [item["content_id"] for item in result["items"]] == [beta, gamma]
        result = client.post("/api/images/query", json={
            "similar_to_content_id": gamma, "text": "beta",
        }).json()
        assert result["total"] == 1 and result["items"][0]["semantic_score"] == 0.6
        result = client.post("/api/images/query", json={"semantic": "blue", "similar_to_content_id": gamma}).json()
        assert [item["content_id"] for item in result["items"]] == [beta]

        def missing_model(*args, **kwargs):
            raise ImportError("Optional model unavailable")

        monkeypatch.setattr(service, "search_text", missing_model)
        result = client.post("/api/images/query", json={"semantic": "blue", "text": "alpha"}).json()
        assert result["total"] == 1 and result["items"][0]["semantic_score"] is None
        result = client.post("/api/images/query", json={"semantic": "blue", "similar_to_content_id": gamma}).json()
        assert [item["content_id"] for item in result["items"]] == [alpha, beta]
