"""JobContext interface (lead-owned contract; runner implementation in jobs/runner.py).

Long-running stages (scan, dedup, ai, export) receive a JobContext and MUST:
- call ``ctx.check()`` frequently (at least every ~0.5 s of work / every batch):
  it blocks while paused and raises ``JobCancelled`` when cancellation was requested;
- report progress via ``ctx.progress`` (cheap; the runner throttles DB writes);
- report per-item failures via ``ctx.error`` and continue (never abort the job for one file);
- persist resume state via ``ctx.checkpoint(dict)`` at safe points.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class JobCancelled(Exception):
    pass


class JobContext(ABC):
    job_id: int
    kind: str
    params: dict[str, Any]
    db_path: Path

    @abstractmethod
    def check(self) -> None:
        """Block while paused; raise JobCancelled if cancel requested."""

    @abstractmethod
    def progress(self, done: int | None = None, total: int | None = None, *, stage: str | None = None,
                 add_done: int = 0, add_bytes: int = 0, message: str | None = None) -> None: ...

    @abstractmethod
    def error(self, path: str | None, stage: str, message: str) -> None: ...

    @abstractmethod
    def checkpoint(self, state: dict[str, Any]) -> None: ...

    @abstractmethod
    def get_checkpoint(self) -> dict[str, Any] | None: ...

    @abstractmethod
    def log(self, level: str, message: str, **data: Any) -> None: ...


class NullJobContext(JobContext):
    """For tests and synchronous library use."""

    def __init__(self, db_path: Path | str = ":memory:", params: dict | None = None, kind: str = "test"):
        self.job_id = 0
        self.kind = kind
        self.params = params or {}
        self.db_path = Path(db_path)
        self.errors: list[tuple[str | None, str, str]] = []
        self._ckpt: dict | None = None
        self.cancelled = False

    def check(self) -> None:
        if self.cancelled:
            raise JobCancelled()

    def progress(self, done=None, total=None, *, stage=None, add_done=0, add_bytes=0, message=None) -> None:
        pass

    def error(self, path, stage, message) -> None:
        self.errors.append((path, stage, message))

    def checkpoint(self, state) -> None:
        self._ckpt = state

    def get_checkpoint(self):
        return self._ckpt

    def log(self, level, message, **data) -> None:
        pass
