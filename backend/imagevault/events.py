"""In-process hooks (lead-owned). Libraries (Codex B) fire `library_switched` after settings.data_dir changes;
modules holding per-library caches (AI indexes, search, thumbnails) register a reset callback."""
from __future__ import annotations

from typing import Callable

_on_switch: list[Callable[[], None]] = []


def on_library_switch(fn: Callable[[], None]) -> Callable[[], None]:
    _on_switch.append(fn)
    return fn


def library_switched() -> None:
    for fn in list(_on_switch):
        fn()
