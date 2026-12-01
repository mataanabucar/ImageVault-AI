"""Regressions for the v0.3.0 Codex safety review fixes."""
import sqlite3
import subprocess
from pathlib import Path

import pytest

from imagevault import safety
from imagevault.config import Settings, set_settings
from imagevault.db.database import SCHEMA_VERSION, init_db


def test_norm_keeps_drive_roots():
    assert safety.norm("C:\\") == safety.norm(safety.norm("C:\\"))
    assert safety.is_within("C:\\Users\\x", safety.norm("C:\\"))
    assert not safety.is_within("D:\\x", "C:\\")


def test_migration_backup_is_published_complete(tmp_path):
    db = tmp_path / "imagevault.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t(x)")
        conn.execute("PRAGMA user_version=2")
    init_db(db)
    names = sorted(p.name for p in (tmp_path / "backups").iterdir())
    assert len(names) == 1 and names[0].startswith("pre-migration-v2-") and names[0].endswith(".db")
    with sqlite3.connect(tmp_path / "backups" / names[0]) as b:
        assert b.execute("PRAGMA user_version").fetchone()[0] == 2
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_storage_clear_has_no_logs_target(tmp_path):
    from imagevault.api.routes.storage import CacheTarget
    with pytest.raises(Exception):
        CacheTarget(target="logs")


def test_model_install_refuses_cache_junction(tmp_path):
    from imagevault.ai import model_store
    set_settings(Settings(data_dir=tmp_path / "data"))
    hub = tmp_path / "data" / "models" / "hf" / "hub"
    (hub / "models--x").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    model_store._assert_no_reparse_points(hub)
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(hub / "models--x" / "blobs"), str(outside)], capture_output=True)
    if r.returncode:
        pytest.skip("cannot create junction")
    with pytest.raises(safety.SafetyError):
        model_store._assert_no_reparse_points(hub)
