from __future__ import annotations

import io
import os
import subprocess
from contextlib import closing

import pytest
from PIL import Image

from imagevault import safety
from imagevault.api.routes.sources import _register_source
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import NullJobContext
from imagevault.media.decode import DecodeError, decode_image, sniff_format
from imagevault.scanner import discovery, pipeline
from imagevault.scanner.identity import source_snapshot


@pytest.fixture
def library(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)
    settings.ensure_dirs()
    init_db(settings.db_path)
    source = tmp_path / "source"
    source.mkdir()
    with closing(connect(settings.db_path)) as conn:
        row, _ = _register_source(conn, str(source), None, False, settings.data_dir, [])
        conn.execute("UPDATE sources SET drive_type='ssd' WHERE id=?", (row["id"],))
    try:
        yield settings, source
    finally:
        set_settings(previous)


def _png(path, color="red", size=(64, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "PNG")
    return path


def _scan(settings, job_id, **params):
    with closing(connect(settings.db_path)) as conn:
        targets = source_snapshot(conn, None)
    ctx = NullJobContext(settings.db_path, {"sources": targets, "run_dedup": False, **params})
    ctx.job_id = job_id
    pipeline.run_scan(ctx)
    return ctx


def test_scan_incremental_and_read_only(library, monkeypatch):
    settings, source = library
    wrong_extension = _png(source / "Pictures" / "IMG_0123.bin")
    hidden = _png(source / ".hidden" / "no_extension", "blue")
    personal = _png(source / "AppData" / "Roaming" / "Telegram Desktop" / "photo.png", "green")
    tiny = _png(source / "designs" / "sprite.png", "pink", size=(5, 6))
    corrupt = source / "broken.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff" + bytes(20))
    excluded = _png(source / "Thumbs.db")
    windows = _png(source / "Windows" / "system.png")
    cache = _png(source / "AppData" / "Local" / "Google" / "Chrome" / "User Data" / "Cache" / "app.png")
    protected = _png(source / "exported" / "app.png")
    with closing(connect(settings.db_path)) as conn:
        conn.execute("INSERT INTO exports(dest_root,layout,state,created_at) VALUES (?,?,?,?)",
                     (str(protected.parent), "original", "completed", utcnow()))
    settings.prefs.thumbnail_size = 32

    calls = []
    analyze_calls = []
    original_open = safety.open_source_readonly

    def track_open(path):
        calls.append(os.fsdecode(path))
        return original_open(path)

    def no_analysis(image):
        analyze_calls.append(image)
        raise NotImplementedError

    monkeypatch.setattr(safety, "open_source_readonly", track_open)
    monkeypatch.setattr(pipeline.analysis, "analyze", no_analysis)
    original_files = [wrong_extension, hidden, personal, tiny, corrupt, excluded, windows, cache, protected]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in original_files}
    ctx = _scan(settings, 1)
    assert any(stage == "decode" and path == str(corrupt) for path, stage, _ in ctx.errors)
    assert ctx.get_checkpoint() == {"completed_sources": [1]}
    assert set(calls) == {str(path) for path in [wrong_extension, hidden, personal, tiny, corrupt]}
    assert len(calls) == 5
    assert len(analyze_calls) == 4

    with closing(connect(settings.db_path)) as conn:
        rows = {row["path"]: dict(row) for row in conn.execute(
            """SELECT f.*,c.decode_status,c.thumb_path,c.phash FROM files f
               LEFT JOIN contents c ON c.id=f.content_id"""
        )}
        assert rows[str(wrong_extension)]["ext_mismatch"] == 1
        assert rows[str(wrong_extension)]["detected_format"] == "png"
        assert rows[str(hidden)]["decode_status"] == "ok"
        assert rows[str(personal)]["origin"] == "user"
        assert rows[str(personal)]["excluded"] == 0
        assert rows[str(tiny)]["excluded"] == 0
        assert rows[str(corrupt)]["decode_status"] == "corrupt"
        assert rows[str(excluded)]["excluded"] == 1
        assert rows[str(excluded)]["content_id"] is None
        assert rows[str(personal)]["phash"] is None
        assert {row[0] for row in conn.execute("SELECT path FROM excluded_dirs")} == {
            str(windows.parent), str(cache.parent), str(protected.parent),
        }
    with Image.open(settings.data_dir / rows[str(wrong_extension)]["thumb_path"]) as thumb:
        assert thumb.format == "WEBP"
        assert max(thumb.size) == 32

    calls.clear()
    analyze_calls.clear()
    _scan(settings, 2)
    assert calls == []
    assert analyze_calls == []
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in original_files}

    renamed = hidden.with_name("new_name")
    hidden.rename(renamed)
    _scan(settings, 3)
    with closing(connect(settings.db_path)) as conn:
        indexed = dict(conn.execute("SELECT path,status FROM files"))
        assert indexed[str(hidden)] == "missing"
        assert indexed[str(renamed)] == "analyzed"
        assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == 5
    assert analyze_calls == []


def test_links_are_not_followed(library):
    settings, source = library
    other = source.parent / "outside"
    _png(other / "external.png")
    link = source / "linked"
    try:
        link.symlink_to(other, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("Directory symlinks unavailable")
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(other)],
                                capture_output=True)
        if result.returncode:
            pytest.skip("Directory symlinks and junctions unavailable")
    _png(source / "safe.png")
    _scan(settings, 1)
    with closing(connect(settings.db_path)) as conn:
        assert [row[0] for row in conn.execute("SELECT name FROM files")] == ["safe.png"]


def test_registered_root_junction_swap_is_rejected(library):
    settings, source = library
    other = source.parent / "outside"
    _png(other / "external.png")
    source.rename(source.with_name("original"))
    if os.name == "nt":
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(source), str(other)],
                                capture_output=True)
        if result.returncode:
            pytest.skip("Directory junctions unavailable")
    else:
        source.symlink_to(other, target_is_directory=True)
    ctx = _scan(settings, 1)
    assert ctx.errors == [(str(source), "discovery", "Source is error")]
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT status FROM sources").fetchone()[0] == "error"
        assert conn.execute("SELECT count(*) FROM files").fetchone()[0] == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows directory and file handles")
def test_windows_scan_pins_directories_and_files(library, monkeypatch):
    settings, source = library
    photo = _png(source / "nested" / "kept.png")
    real_scandir, real_open = discovery.os.scandir, safety.open_source_readonly
    checked = set()

    def scandir(path):
        if path == str(photo.parent):
            for pinned in (source, photo.parent):
                with pytest.raises(PermissionError):
                    pinned.rename(pinned.with_name("moved"))
            checked.add("directories")
        return real_scandir(path)

    def open_file(path):
        with pytest.raises(PermissionError):
            photo.rename(photo.with_name("moved.png"))
        checked.add("file")
        return real_open(path)

    monkeypatch.setattr(discovery.os, "scandir", scandir)
    monkeypatch.setattr(safety, "open_source_readonly", open_file)
    assert _scan(settings, 1).errors == []
    assert checked == {"directories", "file"}


def test_registered_root_directory_replacement_is_rejected(library):
    settings, source = library
    source.rename(source.with_name("original"))
    _png(source / "replacement.png")
    ctx = _scan(settings, 1)
    assert ctx.errors == [(str(source), "discovery", "Registered directory identity changed")]
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT status FROM sources").fetchone()[0] == "error"
        assert conn.execute("SELECT count(*) FROM files").fetchone()[0] == 0


def test_walk_prunes_directory_by_export_identity(library, monkeypatch):
    settings, source = library
    protected = _png(source / "output" / "protected.png")
    kept = _png(source / "kept.png")
    alias = source.parent / "export-alias"
    alias.mkdir()
    with closing(connect(settings.db_path)) as conn:
        conn.execute("INSERT INTO exports(dest_root,layout,state,created_at) VALUES (?,?,?,?)",
                     (str(alias), "original", "completed", utcnow()))

    real_identity = discovery.directory_identity

    def identify(path):
        if safety.norm(path) == safety.norm(alias):
            return real_identity(protected.parent)
        return real_identity(path)

    monkeypatch.setattr(discovery, "directory_identity", identify)
    real_scandir = discovery.os.scandir

    def scandir(path):
        assert safety.norm(path) != safety.norm(protected.parent)
        return real_scandir(path)

    monkeypatch.setattr(discovery.os, "scandir", scandir)
    assert _scan(settings, 1).errors == []
    with closing(connect(settings.db_path)) as conn:
        assert [row[0] for row in conn.execute("SELECT path FROM files")] == [str(kept)]
        assert tuple(conn.execute("SELECT path,rule_id FROM excluded_dirs").fetchone()) == (
            str(protected.parent), "safety.forbidden",
        )


@pytest.mark.parametrize("failure", ["offline_then_online", "root_scandir", "root_iteration"])
def test_incomplete_root_walk_preserves_unvisited_index(library, monkeypatch, failure):
    settings, source = library
    old = _png(source / "old.png")
    assert _scan(settings, 1).errors == []
    old.rename(source.parent / "moved.png")
    safe = _png(source / "safe.png")

    if failure == "offline_then_online":
        states = iter(("idle", "offline", "idle"))
        monkeypatch.setattr(pipeline, "_source_state", lambda root: next(states, "idle"))
    else:
        real_scandir = discovery.os.scandir

        class LostListing:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __next__(self):
                raise PermissionError("Root listing failed")

        def scandir(path):
            if path != str(source):
                return real_scandir(path)
            if failure == "root_iteration":
                return LostListing()
            raise PermissionError("Root listing failed")

        monkeypatch.setattr(discovery.os, "scandir", scandir)

    ctx = _scan(settings, 2)
    assert any("Incomplete scan coverage" in error for _, _, error in ctx.errors)
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT status FROM files WHERE path=?", (str(old),)).fetchone()[0] == "analyzed"
        assert conn.execute("SELECT 1 FROM files WHERE path=?", (str(safe),)).fetchone() is None


def test_retry_does_not_start_after_deadline(library, monkeypatch):
    settings, source = library
    bad = _png(source / "bad.png")
    attempts = []

    now = [0.0]

    def open_denied(path):
        assert path == str(bad)
        attempts.append(path)
        now[0] = 5.1
        raise PermissionError("Fixture denied")

    monkeypatch.setattr(pipeline, "time", type("ScanClock", (), {"monotonic": staticmethod(lambda: now[0])}))
    monkeypatch.setattr(safety, "open_source_readonly", open_denied)
    assert _scan(settings, 1).errors == [(str(bad), "read", "Fixture denied")]
    assert len(attempts) == 1


def test_rule_overrides_bridge_pruned_ancestor(library):
    settings, source = library
    keep = _png(source / "Windows" / "Pictures" / "keep.png")
    _png(source / "Windows" / "App" / "skip.png")
    with closing(connect(settings.db_path)) as conn:
        conn.execute("INSERT INTO folder_overrides(path,action,created_at) VALUES (?,?,?)",
                     (str(keep.parent), "include", utcnow()))
    _scan(settings, 2)
    with closing(connect(settings.db_path)) as conn:
        assert [tuple(row) for row in conn.execute("SELECT name,excluded,origin FROM files")] == [
            ("keep.png", 0, "uncertain"),
        ]
        assert [row[0] for row in conn.execute("SELECT path FROM excluded_dirs")] == [
            str(source / "Windows" / "App"),
        ]


def test_offline_source_preserves_index(library, monkeypatch):
    settings, source = library
    path = _png(source / "preserved.png")
    _scan(settings, 1)
    monkeypatch.setattr(pipeline, "_source_state", lambda root: "offline")
    ctx = _scan(settings, 2)
    assert ctx.errors
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT status FROM sources").fetchone()[0] == "offline"
        assert conn.execute("SELECT status FROM files WHERE path=?", (str(path),)).fetchone()[0] == "analyzed"


def test_read_retries_are_bounded_and_other_files_continue(library, monkeypatch):
    settings, source = library
    broken = _png(source / "bad.png")
    good = _png(source / "good.png")
    original = safety.open_source_readonly
    attempts = []

    def sometimes_denied(path):
        if path == str(broken):
            attempts.append(path)
            raise PermissionError("Fixture denied")
        return original(path)

    monkeypatch.setattr(safety, "open_source_readonly", sometimes_denied)
    settings.prefs.read_retry_limit = 100_000
    ctx = _scan(settings, 1)
    assert len(attempts) == 2
    assert ctx.errors == [(str(broken), "read", "Fixture denied")]
    with closing(connect(settings.db_path)) as conn:
        assert dict(conn.execute("SELECT path,status FROM files")) == {
            str(broken): "error", str(good): "analyzed",
        }


def test_large_file_uses_one_read_only_handle_and_shares_digest(library, monkeypatch):
    settings, source = library
    one = _png(source / "one.png")
    two = source / "two.png"
    two.write_bytes(one.read_bytes())
    opened = []
    analyzed = []
    real_open = safety.open_source_readonly
    real_decode = pipeline.decode_stream

    def open_once(path):
        opened.append(path)
        return real_open(path)

    def decode(stream, *args, **kwargs):
        analyzed.append(stream.fileno())
        return real_decode(stream, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_MEMORY_LIMIT", 1)
    monkeypatch.setattr(pipeline, "decode_stream", decode)
    monkeypatch.setattr(safety, "open_source_readonly", open_once)
    ctx = _scan(settings, 1)
    assert ctx.errors == []
    assert sorted(opened) == sorted(map(str, (one, two)))
    assert len(analyzed) == 1
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM files").fetchone()[0] == 2


def test_decode_orientation_exif_quantization_and_limits():
    image = Image.new("RGB", (33, 21))
    exif = Image.Exif()
    exif[274] = 6
    exif[271] = "Camera Maker"
    exif[34665] = {36867: "2025:02:03 11:22:33", 42036: "Lens"}
    exif[34853] = {1: "N", 2: (44, 20, 10), 3: "W", 4: (123, 2, 0)}
    stream = io.BytesIO()
    image.save(stream, "JPEG", exif=exif)
    data = stream.getvalue()
    decoded = decode_image(data, "png")
    assert (decoded.width, decoded.height) == (21, 33)
    assert decoded.image.size == (21, 33)
    assert decoded.exif["Orientation"] == 6
    assert decoded.exif["Make"] == "Camera Maker"
    assert decoded.exif["DateTimeOriginal"] == "2025:02:03 11:22:33"
    assert decoded.exif["GPSInfo"]["GPSLatitudeRef"] == "N"
    assert decoded.jpeg_quant_tables
    with pytest.raises(DecodeError):
        decode_image(data[:100])
    with pytest.raises(DecodeError):
        decode_image(data, max_pixels=400)


@pytest.mark.parametrize("format_name", ["JPEG", "PNG", "GIF", "WEBP", "BMP", "TIFF", "HEIF", "AVIF"])
def test_supported_raster_formats(format_name):
    stream = io.BytesIO()
    Image.new("RGB", (20, 16), "pink").save(stream, format_name)
    data = stream.getvalue()
    decoded = decode_image(data, extension="bin")
    assert decoded.format == format_name.lower()
    assert decoded.image.size == (20, 16)
    with pytest.raises(DecodeError):
        decode_image(data[:len(data) // 2])


def test_16bit_png_and_raw_magic():
    image = Image.new("I;16", (3, 1))
    image.putdata([0, 32768, 65535])
    stream = io.BytesIO()
    image.save(stream, "PNG")
    result = decode_image(stream.getvalue(), "raw")
    assert result.bit_depth == 16
    assert result.format == "png"
    assert list(result.image.get_flattened_data()) == [0, 127, 255]
    assert sniff_format(b"II*\x00" + bytes(16), ".nef") == "raw"
    assert sniff_format(b"II*\x00" + bytes(16), ".png") == "tiff"
    assert sniff_format(b"FUJIFILMCCD-RAW") == "raw"
    assert sniff_format(bytes.fromhex("00000018") + b"ftypmif1\x00\x00\x00\x00avifmif1") == "avif"



def test_unreadable_subfolder_does_not_stop_walk(library, monkeypatch):
    """Regression: a permission error on one folder is a coverage gap (reconciliation skipped),
    not a reason to stop indexing the remaining readable folders."""
    import imagevault.scanner.discovery as discovery
    settings, source = library
    # 'a_locked' sorts first so later folders would be lost if the walk stopped
    _png(source / "a_locked" / "secret.png", "black")
    later = [_png(source / f"z_folder{i}" / f"IMG_{i}.png", c) for i, c in enumerate(("red", "blue", "green"))]
    real_scandir = discovery.os.scandir

    def flaky(path):
        if str(path).endswith("a_locked"):
            raise PermissionError(13, "Access is denied", str(path))
        return real_scandir(path)
    monkeypatch.setattr(discovery.os, "scandir", flaky)
    _scan(settings, 1)
    with closing(connect(settings.db_path)) as conn:
        indexed = {r[0] for r in conn.execute("SELECT path FROM files")}
        status = conn.execute("SELECT status FROM sources").fetchone()[0]
    assert {str(p) for p in later} <= indexed
    assert status != "error"


@pytest.mark.skipif(os.name != "nt", reason="Windows file attributes")
@pytest.mark.parametrize("attributes", [0x1000, 0x40000, 0x400000])
def test_cloud_read_requires_opt_in_before_content_is_opened(tmp_path, monkeypatch, attributes):
    from imagevault.scanner import identity

    path = tmp_path / "synthetic-placeholder.png"
    path.write_bytes(b"local test contents")
    monkeypatch.setattr(identity, "file_attributes", lambda _: (attributes | 0x400, 0x9000301A))
    with pytest.raises(identity.CloudOnlyFile, match="cloud-only"):
        safety.open_source_readonly(path)
    with safety.open_source_readonly(path, allow_cloud_downloads=True) as stream:
        assert stream.read() == b"local test contents"


@pytest.mark.skipif(os.name != "nt", reason="Windows file attributes")
@pytest.mark.parametrize("attributes", [0x80000, 0x100000, 0x20])
def test_locally_available_windows_states_remain_readable(tmp_path, monkeypatch, attributes):
    from imagevault.scanner import identity

    path = tmp_path / "local.txt"
    path.write_bytes(b"local contents")
    monkeypatch.setattr(identity, "file_attributes", lambda _: (attributes, 0))
    with safety.open_source_readonly(path) as stream:
        assert stream.read() == b"local contents"


@pytest.mark.skipif(os.name != "nt", reason="Windows file attributes")
def test_scan_preserves_indexed_cloud_only_file_and_reports_skip(library, monkeypatch):
    from imagevault.scanner import identity

    settings, source = library
    placeholder = _png(source / "placeholder.png")
    local = _png(source / "local.png", "blue")
    _scan(settings, 20)
    retained_info = identity.file_attributes

    def metadata(path):
        if os.fspath(path) == os.fspath(placeholder):
            return 0x1000 | 0x400, 0x9000001A
        return retained_info(path)

    monkeypatch.setattr(identity, "file_attributes", metadata)
    original_open = safety.open_source_readonly
    reads = []

    def trace(path, **options):
        stream = original_open(path, **options)
        reads.append(os.fspath(path))
        return stream

    monkeypatch.setattr(safety, "open_source_readonly", trace)
    ctx = _scan(settings, 21, mode="full")
    assert reads == [os.fspath(local)]
    assert any(path == str(placeholder) and stage == "cloud-only" for path, stage, _ in ctx.errors)
    with closing(connect(settings.db_path)) as conn:
        assert tuple(conn.execute("SELECT status,last_scan_job FROM files WHERE path=?", (str(placeholder),)).fetchone()) == ("analyzed", 21)

    ctx = _scan(settings, 22, mode="full", allow_cloud_downloads=True)
    assert str(placeholder) in reads
    assert not ctx.errors


def test_cloud_tag_recognizes_provider_files_but_not_junctions():
    from imagevault.scanner.identity import is_cloud_tag

    assert all(is_cloud_tag(0x9000001A | (index << 12)) for index in range(16))
    assert not is_cloud_tag(0xA0000003)  # mount point / junction
    assert not is_cloud_tag(0xA000000C)  # symbolic link
