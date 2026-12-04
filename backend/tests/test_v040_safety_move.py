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
