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


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def allowed_origins(request, settings: Settings | None = None) -> set[str]:
    """Origins allowed to mutate state: the configured port, the Vite dev server, and the
    request's own Host when it is a loopback literal (same-origin UI on any port).
    DNS-rebinding pages carry a non-loopback Host and are therefore never allowed."""
    settings = settings or get_settings()
    allowed = {f"http://{h}:{p}" for h in ("127.0.0.1", "localhost") for p in (settings.port, 5173)}
    host_hdr = request.headers.get("host", "")
    if host_hdr.rsplit(":", 1)[0] in _LOOPBACK_HOSTS:
        allowed.add(f"http://{host_hdr}")
    return allowed


def origin_allowed(request, settings: Settings | None = None) -> bool:
    """True when the request has no Origin (non-browser client) or exactly one allowed Origin."""
    origins = request.headers.getlist("origin")
    return not origins or (len(origins) == 1 and origins[0] in allowed_origins(request, settings))
