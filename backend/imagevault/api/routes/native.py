"""Native OS integration endpoints (lead-owned)."""
from __future__ import annotations

import asyncio
import threading
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()
_one_dialog = threading.Lock()


class PickIn(BaseModel):
    multiple: bool = True
    initial: Optional[str] = None


class PickOut(BaseModel):
    paths: list[str]
    cancelled: bool


@router.post("/fs/pick-folders", response_model=PickOut)
async def pick_folders(body: PickIn = PickIn()):
    from ...native_dialog import PickerUnavailable, pick_folders as _pick
    if not _one_dialog.acquire(blocking=False):
        raise HTTPException(409, "A folder dialog is already open")
    try:
        paths = await asyncio.to_thread(_pick, body.multiple, body.initial)
    except PickerUnavailable as e:
        raise HTTPException(501, f"Native picker unavailable: {e}")
    finally:
        _one_dialog.release()
    return PickOut(paths=paths, cancelled=not paths)
