"""FastAPI dependencies (lead-owned)."""
from __future__ import annotations

from typing import Iterator
import sqlite3

from ..config import Settings, get_settings
from ..db.database import connect


def get_conn() -> Iterator[sqlite3.Connection]:
    conn = connect(get_settings().db_path)
    try:
        yield conn
    finally:
        conn.close()


def settings_dep() -> Settings:
    return get_settings()
