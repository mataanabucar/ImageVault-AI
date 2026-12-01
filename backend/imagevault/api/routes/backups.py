"""Backup management endpoints."""
import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...backup import create_backup, list_backups, restore_backup
from ...jobs.runner import InvalidJobState
from ..deps import get_conn, settings_dep

router = APIRouter(prefix="/backups")


class BackupRequest(BaseModel):
    label: str | None = Field(None, max_length=100)


class RestoreRequest(BaseModel):
    confirm: str


@router.get("")
def listing(settings=Depends(settings_dep)):
    return list_backups(settings)


@router.post("")
def create(body: BackupRequest | None = None, conn=Depends(get_conn), settings=Depends(settings_dep)):
    return create_backup(settings, conn, label=body.label if body else None)


@router.post("/{name}/restore")
def restore(name: str, body: RestoreRequest, settings=Depends(settings_dep)):
    try:
        return restore_backup(settings, name, body.confirm)
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Backup not found") from exc
    except (ValueError, sqlite3.DatabaseError) as exc:
        raise HTTPException(422, str(exc)) from exc
