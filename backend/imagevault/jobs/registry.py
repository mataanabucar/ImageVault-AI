"""Job handler registry (lead-owned contract).

Handlers: ``@register("scan")\ndef run(ctx: JobContext) -> None``. The runner (jobs/runner.py,
WS-A) looks up handlers here. Submit jobs with ``jobs.runner.get_runner().submit(kind, params) -> job_id``.
Modules defining handlers must be imported by ``jobs.handlers.load_all()`` (WS-A maintains the list).
"""
from __future__ import annotations

from typing import Callable

from .context import JobContext

Handler = Callable[[JobContext], None]
_HANDLERS: dict[str, Handler] = {}


def register(kind: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        _HANDLERS[kind] = fn
        return fn
    return deco


def get_handler(kind: str) -> Handler:
    return _HANDLERS[kind]


def kinds() -> list[str]:
    return sorted(_HANDLERS)
