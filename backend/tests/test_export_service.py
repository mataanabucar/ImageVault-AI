"""Copy-only export, review policy and API coverage."""
from pathlib import Path
import json
import os
import subprocess

from blake3 import blake3
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from imagevault.api.routes import duplicates, exports
from imagevault.api.deps import get_conn, settings_dep
from imagevault.api.schemas import ExportRequest, ImageQuery
from imagevault.config import get_settings, set_settings
from imagevault.dedup.engine import run_dedup
from imagevault.export.service import execute_export, plan_export, plan_quarantine
from imagevault.jobs.context import NullJobContext
from imagevault.safety import SafetyError, open_source_readonly, reserved_export_roots
from test_dedup_pipeline import library  # noqa: F401


def _snapshot(root):
    info = {}
    for image in root.rglob("*"):
        if image.is_file():
            with open_source_readonly(image) as stream:
                info[image] = (blake3(stream.read()).hexdigest(), image.stat().st_mtime_ns)
    return info



def _accept_confirmed(conn):
    """Simulate the user clicking 'Accept recommendation' on every confirmed visual group."""
    conn.execute("UPDATE dup_groups SET status='reviewed', reviewed_at='2026-01-01T00:00:00+00:00' "
                 "WHERE kind='visual' AND status='confirmed'")


def test_export_verified_collision_and_category_layout(library, tmp_path):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    _accept_confirmed(conn)
    before = _snapshot(source)
    original = ids[expected["recommended_original"]]
    for name, score in [("Travel", .9), ("Nature", .7)]:
        cid = conn.execute("INSERT INTO categories(name,created_at) VALUES(?,'now')", (name,)).lastrowid
        conn.execute("""INSERT INTO content_categories(content_id,category_id,source,score,updated_at)
                       VALUES(?,?,'ai',?,'now')""", (original, cid, score))
    root = tmp_path / "destination"
    (root / "Travel").mkdir(parents=True)
    existing = root / "Travel" / ("ORIGINAL.JPG" if os.name == "nt" else "original.jpg")
    existing.write_bytes(b"existing destination file")
    export_id = plan_export(conn, ExportRequest(dest_root=str(root), layout="category", dry_run=False), settings)
    rows = conn.execute("SELECT content_id,src_path,dest_path FROM export_items WHERE export_id=? AND status<>'omitted'", (export_id,)).fetchall()
    assert {r["content_id"] for r in rows} == set(ids.values()) - {ids[p] for p in expected["duplicates"]}
    assert not (root / "Nature").exists()
    chosen = next(r for r in rows if r["content_id"] == original)
    assert Path(chosen["src_path"]) == source / expected["recommended_original"]
    added = Path(chosen["dest_path"])
    assert added.name == "original-1.jpg"
    added.write_bytes(b"created after planning")
    context = NullJobContext()
    result = execute_export(conn, export_id, context, settings)
    assert result["files_verified"] == result["files_copied"] == result["files_planned"] == len(rows)
    assert result["conflicts"] == 2
    assert not context.errors
    assert existing.read_bytes() == b"existing destination file"
    assert added.read_bytes() == b"created after planning"
    assert _snapshot(source) == before
    assert not (root / "Nature").exists()
    for record in conn.execute("SELECT * FROM export_items WHERE export_id=? AND status='verified'", (export_id,)):
        path = Path(record["dest_path"])
        assert blake3(path.read_bytes()).hexdigest() == record["blake3"]
        assert abs(path.stat().st_mtime_ns - before[Path(record["src_path"])][1]) < 1000
    journal = [json.loads(line) for line in Path(result["manifest_path"]).read_text(encoding="utf-8").splitlines()]
    events = [event for event in journal if event["event"] == "verified"]
    assert len(events) == len(rows)
    event = next(event for event in events if event["src_path"] == str(source / expected["recommended_original"]))
    assert Path(event["dest_path"]).name == "original-2.jpg"
    assert event["categories"] == ["Travel", "Nature"]
    assert event["blake3"] == before[source / expected["recommended_original"]][0]
    assert execute_export(conn, export_id, context, settings)["files_verified"] == len(rows)


def test_dry_run_safety_and_quarantine(library, tmp_path):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    _accept_confirmed(conn)
    before = _snapshot(source)
    dest = tmp_path / "never-created"
    req = ExportRequest(dest_root=str(dest), layout="custom", template="{year}/{month:02}/{category}/{name}")
    key = plan_export(conn, req, settings)
    record = conn.execute("""
        SELECT dest_path FROM export_items WHERE export_id=? AND content_id=? AND status='planned'
    """, (key, ids[expected["recommended_original"]])).fetchone()
    assert Path(record["dest_path"]).relative_to(dest).parts == ("2020", "06", "Uncategorized", "original.jpg")
    with pytest.raises(SafetyError):
        execute_export(conn, key, NullJobContext(), settings)
    assert not dest.exists()
    assert str(dest) not in reserved_export_roots(conn)
    for unsafe in (source, source / "child", tmp_path, settings.data_dir):
        with pytest.raises(SafetyError):
            plan_export(conn, ExportRequest(dest_root=str(unsafe)), settings)
    with pytest.raises(ValueError):
        plan_export(conn, req.model_copy(update={"template": "../{name}"}), settings)
    preview = plan_quarantine(conn, settings)
    assert Path(preview.manifest_path).parent == settings.manifests_dir
    payload = json.loads(Path(preview.manifest_path).read_text(encoding="utf-8"))
    would_move = {Path(row["path"]).relative_to(source).as_posix() for row in payload["files"]}
    assert payload["dry_run"] is True
    assert would_move == set(expected["exact_groups"][0][1:]) | set(expected["duplicates"])
    assert preview.files == len(would_move)
    assert preview.groups == 2
    assert _snapshot(source) == before


def test_export_uncertain_filter_and_review_persistence(library, tmp_path):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    group = conn.execute("SELECT id FROM dup_groups WHERE kind='visual' AND status='confirmed'").fetchone()[0]
    original, copy = ids[expected["recommended_original"]], ids["Pictures/converted.png"]
    conn.execute("UPDATE dup_groups SET status='uncertain' WHERE id=?", (group,))
    conn.execute("UPDATE dup_members SET role='keep' WHERE group_id=? AND content_id=?", (group, copy))
    members = {row[0] for row in conn.execute("SELECT content_id FROM dup_members WHERE group_id=?", (group,))}
    for include in (True, False):
        req = ExportRequest(dest_root=str(tmp_path / str(include)), layout="original",
                            include_uncertain_duplicates=include)
        key = plan_export(conn, req, settings)
        rows = conn.execute("SELECT content_id,dest_path FROM export_items WHERE export_id=? AND status<>'omitted'", (key,)).fetchall()
        assert members <= {r["content_id"] for r in rows}
        assert next(Path(r["dest_path"]).name for r in rows if r["content_id"] == original) == "original.jpg"
        assert all(ids[p] in {r["content_id"] for r in rows} for p in expected["variants"])
    preview = plan_quarantine(conn, settings)
    proposed = json.loads(Path(preview.manifest_path).read_text(encoding="utf-8"))["files"]
    assert all(row["group_id"] != group for row in proposed)
    req = ExportRequest(dest_root=str(tmp_path / "filtered"), filter=ImageQuery(path_prefix=str(source / "Pictures"),
                                                                             formats=["png"]))
    key = plan_export(conn, req, settings)
    assert [r[0] for r in conn.execute("SELECT content_id FROM export_items WHERE export_id=?", (key,))] == [copy]
    review = conn.execute("SELECT id FROM dup_groups WHERE id<>? AND kind='visual' ORDER BY id LIMIT 1", (group,)).fetchone()[0]
    conn.execute("UPDATE dup_groups SET user_keep_json=?, status='reviewed' WHERE id=?", (json.dumps([copy]), group))
    conn.execute("UPDATE dup_groups SET status='dismissed' WHERE id=?", (review,))
    run_dedup(conn, NullJobContext(), settings)
    assert tuple(conn.execute("SELECT status,user_keep_json FROM dup_groups WHERE id=?", (group,)).fetchone()) == (
        "reviewed", json.dumps([copy]))
    assert conn.execute("SELECT status FROM dup_groups WHERE id=?", (review,)).fetchone()[0] == "dismissed"


def test_export_recovers_verified_journal_entry(library, tmp_path):
    conn, settings, _, _, _ = library
    root = tmp_path / "recover"
    req = ExportRequest(dest_root=str(root), filter=ImageQuery(text="telegram"), dry_run=False)
    export_id = plan_export(conn, req, settings)
    context = NullJobContext()
    first = execute_export(conn, export_id, context, settings)
    dest = Path(conn.execute("SELECT dest_path FROM export_items WHERE export_id=?", (export_id,)).fetchone()[0])
    manifest = Path(first["manifest_path"])
    old_contents = manifest.read_bytes()
    conn.execute("UPDATE exports SET state='failed' WHERE id=?", (export_id,))
    conn.execute("UPDATE export_items SET status='copied' WHERE export_id=?", (export_id,))
    second = execute_export(conn, export_id, context, settings)
    assert second["files_verified"] == 1
    assert [p for p in root.rglob("*") if p.is_file()] == [dest]
    assert manifest.read_bytes().startswith(old_contents)


def test_export_reports_failed_reread(library, tmp_path, monkeypatch):
    from imagevault.export import service

    conn, settings, source, _, _ = library
    before = _snapshot(source)
    root = tmp_path / "verify-failure"
    req = ExportRequest(dest_root=str(root), filter=ImageQuery(text="telegram"), dry_run=False)
    export_id = plan_export(conn, req, settings)

    def fail(*args, **kwargs):
        raise OSError("Destination checksum verification failed")

    monkeypatch.setattr(service, "_verify_file", fail)
    context = NullJobContext()
    result = execute_export(conn, export_id, context, settings)
    assert result["files_verified"] == 0
    assert result["errors"] == 1
    assert result["state"] == "failed"
    assert not list(root.rglob("*.jpg"))
    monkeypatch.undo()
    result = execute_export(conn, export_id, context, settings)
    assert result["state"] == "completed"
    assert result["files_verified"] == 1
    assert not list(root.rglob(".ivpart-*"))
    assert context.errors and context.errors[0][1] == "copy"
    assert _snapshot(source) == before


def test_http_dedup_and_export_job_workflow(library, tmp_path):
    from imagevault.jobs.runner import get_runner, stop_runner
    from time import monotonic, sleep

    conn, settings, _, _, _ = library
    app = FastAPI()
    app.include_router(duplicates.router, prefix="/api")
    app.include_router(exports.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    saved = get_settings()
    set_settings(settings)
    runner = get_runner()
    # Dependencies in the app normally open independent request connections.
    # Here assertions use the same test connection after each request completes.
    def finished(job):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            state, message = conn.execute("SELECT state,message FROM jobs WHERE id=?", (job["id"],)).fetchone()
            if state in {"completed", "failed"}:
                assert state == "completed", message
                return
            sleep(0.02)
        pytest.fail("Job did not finish")

    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
            response = client.post("/api/dedup/run")
            assert response.status_code == 200, response.text
            finished(response.json())
            summary = client.get("/api/duplicates/summary")
            assert summary.json()["exact_redundant_files"] == 2
            groups = client.get("/api/duplicates/groups?kind=exact&expand=true").json()
            group = groups["items"][0]
            assert len(group["members"][0]["files"]) == 3
            base = f"/api/duplicates/groups/{group['id']}"
            assert client.post(base + "/decision", json={"action": "override", "keep_content_ids": [999]}).status_code == 422
            assert client.post(base + "/decision", json={"action": "accept"}).json()["status"] == "reviewed"
            assert client.post(base + "/decision", json={"action": "reset"}).json()["status"] == "confirmed"
            planned = client.post("/api/exports/plan", json={"dest_root": str(tmp_path / "api-output"),
                                                          "filter": {"text": "telegram"}})
            assert planned.status_code == 200, planned.text
            key = planned.json()["id"]
            with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50001)) as other:
                assert other.post(f"/api/exports/{key}/execute?confirm=1").status_code == 403
            assert client.post(f"/api/exports/{key}/execute?confirm=1",
                               headers={"Origin": "http://foreign.example"}).status_code == 403
            assert client.post(f"/api/exports/{key}/execute").status_code == 409
            response = client.post(f"/api/exports/{key}/execute?confirm=1")
            assert response.status_code == 200, response.text
            finished(response.json())
            items = client.get(f"/api/exports/{key}/items?status=verified").json()
            assert items["total"] == 1
            assert Path(items["items"][0]["dest_path"]).is_file()
    finally:
        stop_runner(runner)
        set_settings(saved)



def _single_export(conn, settings, root):
    return plan_export(conn, ExportRequest(dest_root=str(root), filter=ImageQuery(text="telegram"),
                                           dry_run=False), settings)


def test_resume_rejects_a_manifest_hard_link(library, tmp_path):
    conn, settings, source, _, _ = library
    key = _single_export(conn, settings, tmp_path / "hard-link-output")
    previous = execute_export(conn, key, NullJobContext(), settings)
    assert previous["state"] == "completed"
    manifest = Path(previous["manifest_path"])
    source_file = next(source.rglob("telegram.jpg"))
    with open_source_readonly(source_file) as handle:
        original = handle.read()
    manifest.unlink()  # Replace a fixture-only app manifest.
    os.link(source_file, manifest)
    conn.execute("UPDATE exports SET state='failed' WHERE id=?", (key,))
    with pytest.raises(SafetyError, match="application-owned regular file"):
        execute_export(conn, key, NullJobContext(), settings)
    with open_source_readonly(source_file) as handle:
        assert handle.read() == original


def _make_junction(link, target):
    if os.name == "nt":
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True, text=True)
        if result.returncode:
            pytest.skip(f"Cannot create junction: {result.stdout} {result.stderr}")
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("after_check", [False, True])
def test_export_refuses_junction_redirection(library, tmp_path, monkeypatch, after_check):
    from imagevault.export import service

    conn, settings, source, _, _ = library
    root = tmp_path / "junction-output"
    key = _single_export(conn, settings, root)
    dest = Path(conn.execute("SELECT dest_path FROM export_items WHERE export_id=?", (key,)).fetchone()[0])
    before = _snapshot(source)
    root.mkdir()
    link = (root / "race-target") if after_check else dest.parent
    link.parent.mkdir(parents=True, exist_ok=True)
    _make_junction(link, source)
    if after_check:
        # Deliver the path resolution that a swap would have caused at open,
        # independently of the directory pins that block swaps on Windows.
        create = service.create_new_file
        monkeypatch.setattr(service, "create_new_file",
                            lambda path, **opts: create(link / path.name, **opts))
    try:
        result = execute_export(conn, key, NullJobContext(), settings)
        assert result["state"] == "failed"
        assert result["errors"] == 1
        assert _snapshot(source) == before
        assert not list(source.glob(".ivpart-*"))
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


@pytest.mark.parametrize("change", ["edit", "missing"])
def test_omitted_exact_copy_is_rechecked(library, tmp_path, change):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    root = tmp_path / "changed-output"
    key = plan_export(conn, ExportRequest(dest_root=str(root), dry_run=False), settings)
    changed = source / expected["exact_groups"][0][-1]
    assert conn.execute("SELECT status FROM export_items WHERE export_id=? AND src_path=?",
                        (key, str(changed))).fetchone()[0] == "omitted"
    if change == "edit":
        with open_source_readonly(changed) as handle, Image.open(handle) as image:
            edited = image.copy()
        ImageDraw.Draw(edited).rectangle((12, 12, 44, 44), fill="blue")
        edited.save(changed, format="JPEG")
        with open_source_readonly(changed) as handle:
            expected_bytes = handle.read()
    else:
        changed.unlink()  # Remove a synthetic fixture to simulate an unreadable path.
        conn.execute("UPDATE files SET status='missing' WHERE path=?", (str(changed),))
    preview = plan_quarantine(conn, settings)
    proposed = json.loads(Path(preview.manifest_path).read_text(encoding="utf-8"))["files"]
    assert str(changed) not in {row["path"] for row in proposed}
    result = execute_export(conn, key, NullJobContext(), settings)
    item = conn.execute("SELECT * FROM export_items WHERE export_id=? AND src_path=?",
                        (key, str(changed))).fetchone()
    assert "changed since scan" in item["note"]
    if change == "edit":
        assert result["state"] == "completed"
        assert item["status"] == "verified"
        assert Path(item["dest_path"]).read_bytes() == expected_bytes
        assert item["blake3"] == blake3(expected_bytes).hexdigest()
    else:
        assert result["state"] == "failed"
        assert item["status"] == "error"


def test_exact_group_dismissal_keeps_each_path(library, tmp_path):
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    copies = expected["exact_groups"][0]
    conn.execute("UPDATE dup_groups SET status='dismissed' WHERE kind='exact'")
    key = plan_export(conn, ExportRequest(dest_root=str(tmp_path / "dismissed")), settings)
    paths = {row[0] for row in conn.execute("SELECT src_path FROM export_items WHERE export_id=? AND status<>'omitted'", (key,))}
    assert {str(source / path) for path in copies} <= paths
    preview = plan_quarantine(conn, settings)
    proposed = json.loads(Path(preview.manifest_path).read_text(encoding="utf-8"))["files"]
    assert {str(source / path) for path in copies}.isdisjoint(row["path"] for row in proposed)


def test_execute_reserves_root_and_quarantine_remains_in_data(library, tmp_path):
    conn, settings, _, _, _ = library
    root = tmp_path / "reservation"
    key = _single_export(conn, settings, root)
    assert str(root) not in reserved_export_roots(conn)
    assert execute_export(conn, key, NullJobContext(), settings)["state"] == "completed"
    assert str(root) in reserved_export_roots(conn)
    directory = settings.manifests_dir
    owned = directory.with_name("stored-manifests")
    directory.rename(owned)
    _make_junction(directory, root)
    try:
        with pytest.raises(SafetyError):
            plan_quarantine(conn, settings)
        assert not list(root.glob("quarantine-*"))
    finally:
        if os.name == "nt":
            directory.rmdir()
        else:
            directory.unlink()
        owned.rename(directory)



def test_dry_run_does_not_block_source_registration(library, tmp_path):
    from imagevault.api.routes import sources

    conn, settings, _, _, _ = library
    folder = tmp_path / "new-source"
    folder.mkdir()
    key = plan_export(conn, ExportRequest(dest_root=str(folder)), settings)
    app = FastAPI()
    app.include_router(sources.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    with TestClient(app) as client:
        response = client.post("/api/sources", json={"path": str(folder)})
    assert response.status_code == 200, response.text
    conn.execute("UPDATE exports SET dry_run=0 WHERE id=?", (key,))
    with pytest.raises(SafetyError):
        execute_export(conn, key, NullJobContext(), settings)


def test_destination_overlap_uses_directory_identity(library, tmp_path, monkeypatch):
    from imagevault.export import paths

    conn, settings, source, _, _ = library
    alias = tmp_path / "alias"
    alias.mkdir()
    identity = paths.directory_identity
    monkeypatch.setattr(paths, "directory_identity", lambda path: identity(source if path == alias else path))
    with pytest.raises(SafetyError, match="filesystem alias"):
        plan_export(conn, ExportRequest(dest_root=str(alias / "child")), settings)


@pytest.mark.parametrize("after_publish", [False, True])
def test_export_recovers_after_crash(library, tmp_path, monkeypatch, after_publish):
    from imagevault.export import service

    class ProcessExit(BaseException):
        pass

    conn, settings, _, _, _ = library
    root = tmp_path / "crash-output"
    export_id = _single_export(conn, settings, root)
    dest = Path(conn.execute("SELECT dest_path FROM export_items WHERE export_id=?", (export_id,)).fetchone()[0])

    def crash_during_copy(conn, ctx, item, src, dst, *args):
        dst.write(src.read(64))
        dst.flush()
        raise ProcessExit

    journal = service._journal

    def crash_after_publish(handle, record):
        if record["event"] == "verified":
            raise ProcessExit
        journal(handle, record)

    target, crash = ("_journal", crash_after_publish) if after_publish else ("_stage_bytes", crash_during_copy)
    with monkeypatch.context() as patch:
        patch.setattr(service, target, crash)
        with pytest.raises(ProcessExit):
            execute_export(conn, export_id, NullJobContext(), settings)
    assert dest.exists() is after_publish
    assert conn.execute("SELECT status FROM export_items WHERE export_id=?", (export_id,)).fetchone()[0] == "copying"
    if not after_publish:
        stage, = dest.parent.glob(".ivpart-*")
        assert stage.stat().st_size == 64
    unrelated = dest.parent / ".ivpart-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    unrelated.write_bytes(b"the owner's file")
    result = execute_export(conn, export_id, NullJobContext(), settings)
    assert result["state"] == "completed"
    assert result["files_verified"] == 1
    assert list(dest.parent.glob("*.jpg")) == [dest]
    assert list(dest.parent.glob(".ivpart-*")) == [unrelated]
    assert unrelated.read_bytes() == b"the owner's file"


def test_unreviewed_confirmed_groups_omit_nothing(library, tmp_path):
    """R-C5/S-11: automatic 'confirmed' status alone never omits a non-identical image."""
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    assert conn.execute("SELECT COUNT(*) FROM dup_groups WHERE kind='visual' AND status='confirmed'").fetchone()[0] >= 1
    dest = tmp_path / "unreviewed"
    key = plan_export(conn, ExportRequest(dest_root=str(dest), dry_run=False), settings)
    execute_export(conn, key, NullJobContext(), settings)
    exported = {r[0] for r in conn.execute(
        "SELECT content_id FROM export_items WHERE export_id=? AND status='verified'", (key,))}
    assert {ids[p] for p in expected["duplicates"]} <= exported
    payload = json.loads(Path(plan_quarantine(conn, settings).manifest_path).read_text(encoding="utf-8"))
    visual = {ids[p] for p in expected["duplicates"]}
    assert not any(row.get("content_id") in visual for row in payload["files"])


def test_same_size_edit_with_preserved_mtime_is_not_omitted(library, tmp_path):
    """C3: an omitted 'byte-identical' copy is re-hashed; a same-size edit keeps its mtime yet is exported."""
    conn, settings, source, expected, ids = library
    run_dedup(conn, NullJobContext(), settings)
    copy = source / expected["exact_groups"][0][1]
    st = copy.stat()
    data = bytearray(copy.read_bytes())
    data[-3] ^= 0xFF  # same size, different bytes
    copy.write_bytes(bytes(data))
    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns))  # test fixture edit only (synthetic tmp file)
    dest = tmp_path / "edited"
    key = plan_export(conn, ExportRequest(dest_root=str(dest), dry_run=False), settings)
    execute_export(conn, key, NullJobContext(), settings)
    srcs = {Path(r[0]) for r in conn.execute(
        "SELECT src_path FROM export_items WHERE export_id=? AND status='verified'", (key,))}
    assert copy in srcs
