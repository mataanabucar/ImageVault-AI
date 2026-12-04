"""Lead: identity-pinned, hash-verified, no-replace moves inside a managed archive (safety.move_managed_file)."""
import os
import subprocess

import blake3
import pytest

from imagevault import safety


def _file(path, data=b"image-bytes"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return blake3.blake3(data).hexdigest()


def test_move_verifies_and_keeps_identity(tmp_path):
    root = tmp_path / "archive"
    src = root / "A" / "x.jpg"
    digest = _file(src)
    with safety.open_managed_file(src) as h:
        ident = safety.check_managed_file(h, src)
    got = safety.move_managed_file(root, src, root / "B" / "C" / "y.jpg", identity=ident, blake3_hex=digest)
    assert list(got) == list(ident)
    assert not src.exists() and (root / "B" / "C" / "y.jpg").read_bytes() == b"image-bytes"


def test_move_never_overwrites(tmp_path):
    root = tmp_path / "archive"
    src, dst = root / "x.jpg", root / "y.jpg"
    digest = _file(src)
    _file(dst, b"someone else's file")
    with pytest.raises(FileExistsError):
        safety.move_managed_file(root, src, dst, blake3_hex=digest)
    assert src.read_bytes() == b"image-bytes" and dst.read_bytes() == b"someone else's file"


def test_move_refuses_changed_content(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    _file(src)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "y.jpg", blake3_hex="0" * 64)
    assert src.exists() and not (root / "y.jpg").exists()


def test_move_refuses_changed_identity(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    digest = _file(src)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "y.jpg", identity=(1, 2), blake3_hex=digest)


def test_move_refuses_outside_root(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    digest = _file(src)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, tmp_path / "elsewhere" / "x.jpg", blake3_hex=digest)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, tmp_path / "outside.jpg", root / "x2.jpg")
    assert src.exists()


def test_move_refuses_hardlinked_file(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    digest = _file(src)
    os.link(src, tmp_path / "other-link.jpg")
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "y.jpg", blake3_hex=digest)


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows-only")
def test_move_refuses_junction_in_destination(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    digest = _file(src)
    outside = tmp_path / "outside"
    outside.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "J"), str(outside)], check=True, capture_output=True)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "J" / "x.jpg", blake3_hex=digest)
    assert src.exists() and not any(outside.iterdir())


def test_pinned_tree_blocks_swapping_a_folder_for_a_junction(tmp_path):
    root = tmp_path / "archive"
    _file(root / "A" / "B" / "x.jpg")
    with safety.pinned_tree(root, root / "A" / "B" / "x.jpg"):
        with pytest.raises(OSError):
            os.rename(root / "A", tmp_path / "A-moved")       # cannot rename a pinned component
        with pytest.raises(OSError):
            os.rename(root / "A" / "B", root / "A" / "B2")
    os.rename(root / "A", tmp_path / "A-moved")               # released afterwards


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows-only")
def test_pinned_tree_refuses_existing_junction_component(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    outside = tmp_path / "source"
    _file(outside / "photo.jpg")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "J"), str(outside)], check=True, capture_output=True)
    with pytest.raises(safety.SafetyError):
        with safety.pinned_tree(root, root / "J" / "photo.jpg"):
            pass
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, root / "J" / "photo.jpg", root / "moved.jpg")
    assert (outside / "photo.jpg").read_bytes() == b"image-bytes"


def test_root_identity_mismatch_refused(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    digest = _file(src)
    real = safety.directory_identity(root)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "y.jpg", blake3_hex=digest, root_identity=(real[0], real[1] + 1))
    assert src.exists()
    assert list(safety.move_managed_file(root, src, root / "y.jpg", blake3_hex=digest, root_identity=real))


def test_refused_move_creates_no_folders(tmp_path):
    root = tmp_path / "archive"
    src = root / "x.jpg"
    _file(src)
    with pytest.raises(safety.SafetyError):
        safety.move_managed_file(root, src, root / "new" / "deep" / "y.jpg", blake3_hex="0" * 64)
    assert not (root / "new").exists()


def _make_junction_in_place(directory, target):
    """What an attacker would do: open the EMPTY directory with write access (allowed by our share mode) and
    set a mount-point reparse point on it (FSCTL_SET_REPARSE_POINT)."""
    import ctypes as ct
    import struct
    from ctypes import wintypes as win
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = win.HANDLE
    k.CreateFileW.argtypes = [win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID, win.DWORD, win.DWORD, win.HANDLE]
    k.DeviceIoControl.argtypes = [win.HANDLE, win.DWORD, win.LPVOID, win.DWORD, win.LPVOID, win.DWORD,
                                  ct.POINTER(win.DWORD), win.LPVOID]
    h = k.CreateFileW(str(directory), 0x40000000, 7, None, 3, 0x02000000 | 0x00200000, None)
    if h == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        sub = ("\\??\\" + str(target)).encode("utf-16-le")
        prt = str(target).encode("utf-16-le")
        path_buf = sub + b"\0\0" + prt + b"\0\0"
        data = struct.pack("<HHHH", 0, len(sub), len(sub) + 2, len(prt)) + path_buf
        buf = struct.pack("<IHH", 0xA0000003, len(data), 0) + data
        out = win.DWORD()
        if not k.DeviceIoControl(h, 0x000900A4, buf, len(buf), None, 0, ct.byref(out), None):
            raise ct.WinError(ct.get_last_error())
    finally:
        k.CloseHandle(h)


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse points")
def test_pinned_tree_detects_directory_turned_into_junction(tmp_path):
    root = tmp_path / "archive"
    (root / "E").mkdir(parents=True)            # empty directory, pinned below
    outside = tmp_path / "source"
    outside.mkdir()
    with pytest.raises(safety.SafetyError, match="reparse"):
        with safety.pinned_tree(root, root / "E" / "x.jpg"):
            _make_junction_in_place(root / "E", outside)     # the residual race, done deliberately
    assert not any(outside.iterdir())


def test_move_back_when_destination_check_fails(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    src = root / "A" / "x.jpg"
    digest = _file(src)
    real_verify = safety._Pins.verify
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 3:                         # the post-rename check
            raise safety.SafetyError("simulated reparse change")
        return real_verify(self)

    monkeypatch.setattr(safety._Pins, "verify", flaky)
    with pytest.raises(safety.SafetyError, match="moved back"):
        safety.move_managed_file(root, src, root / "B" / "y.jpg", blake3_hex=digest)
    assert src.read_bytes() == b"image-bytes" and not (root / "B" / "y.jpg").exists()


def test_relative_publish_remains_contained_after_directory_reparse_change(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    parent = root / "destination"
    parent.mkdir()
    outside = tmp_path / "protected"
    outside.mkdir()
    stage = root / "stage"
    rename = safety._nt_set
    changed = False

    def swap_then_rename(*args):
        nonlocal changed
        _make_junction_in_place(parent, outside)
        changed = True
        return rename(*args)

    with safety.create_new_file(stage, staged=True) as handle:
        handle.write(b"verified copy")
        monkeypatch.setattr(safety, "_nt_set", swap_then_rename)
        try:
            safety.publish_export_stage(handle, stage, parent / "copy")
        except (safety.SafetyError, OSError):
            pass
    assert changed
    assert not list(outside.iterdir())


def test_app_lock_excludes_a_second_live_server(tmp_path):
    with safety.hold_app_instance(tmp_path):
        with pytest.raises((safety.SafetyError, OSError)):
            with safety.hold_app_instance(tmp_path):
                pytest.fail("A second server acquired the same data directory")
    with safety.hold_app_instance(tmp_path):
        pass
