"""Directory identities and read-only directory handles for the scanner."""
from __future__ import annotations

import ctypes
import json
import os
import stat
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path


class UnsafePath(OSError):
    pass


def is_reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


class _FileInformation(ctypes.Structure):
    _fields_ = [
        ("attributes", wintypes.DWORD),
        ("creation", wintypes.FILETIME),
        ("access", wintypes.FILETIME),
        ("write", wintypes.FILETIME),
        ("serial", wintypes.DWORD),
        ("size_high", wintypes.DWORD),
        ("size_low", wintypes.DWORD),
        ("links", wintypes.DWORD),
        ("index_high", wintypes.DWORD),
        ("index_low", wintypes.DWORD),
    ]


@lru_cache(maxsize=1)
def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(_FileInformation))
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    return kernel


@contextmanager
def _windows_metadata(path, *, pin):
    kernel = _kernel()
    native_path = path
    if path.startswith("\\\\") and not path.startswith(("\\\\?\\", "\\\\.\\")):
        native_path = "\\\\?\\UNC\\" + path[2:]
    elif len(path) >= 248 and not path.startswith(("\\\\?\\", "\\\\.\\")):
        native_path = "\\\\?\\" + path
    # BACKUP_SEMANTICS opens a directory. OPEN_REPARSE_POINT opens the final
    # component itself when pinning. The caller holds each ancestor in order.
    flags = 0x02000000 | (0x00200000 if pin else 0)
    share = 1 if pin else 7  # FILE_SHARE_READ or READ | WRITE | DELETE
    # Attribute-only access does not participate in Windows sharing checks.
    access = 0x81 if pin else 0x80  # FILE_READ_ATTRIBUTES | FILE_READ_DATA when pinned
    handle = kernel.CreateFileW(native_path, access, share, None, 3, flags, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error(), f"Cannot open directory: {path}")
    try:
        info = _FileInformation()
        if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error(), f"Cannot identify directory: {path}")
        if pin and info.attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise UnsafePath(f"Reparse point: {path}")
        yield info
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def open_directory(path, *, pin=False):
    """Read directory metadata, optionally denying writes and renames while held."""
    path = os.fspath(path)
    if os.name != "nt":
        info = os.lstat(path) if pin else os.stat(path)
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode) or not info.st_ino:
            raise UnsafePath(f"Cannot establish directory identity: {path}")
        yield f"{info.st_dev:x}:{info.st_ino:x}"
        return

    with _windows_metadata(path, pin=pin) as info:
        file_id = (info.index_high << 32) | info.index_low
        if not file_id or not info.attributes & stat.FILE_ATTRIBUTE_DIRECTORY:
            raise UnsafePath(f"Cannot establish directory identity: {path}")
        yield f"{info.serial:08x}:{file_id:016x}"


@contextmanager
def pin_file(path):
    """Hold a Windows metadata handle so the read-only data open cannot be redirected."""
    if os.name != "nt":
        yield
        return
    with _windows_metadata(path, pin=True) as info:
        if info.attributes & stat.FILE_ATTRIBUTE_DIRECTORY:
            raise UnsafePath(f"Expected a file: {path}")
        yield


def directory_identity(path):
    with open_directory(path) as identity:
        return identity


@contextmanager
def pin_chain(path):
    path = Path(path)
    with ExitStack() as stack:
        yield {
            str(part): stack.enter_context(open_directory(part, pin=True))
            for part in (*reversed(path.parents), path)
        }


def identity_key(source_id):
    return f"source-directory:{source_id}"


def source_snapshot(conn, source_ids):
    selected = None if source_ids is None else set(source_ids)
    rows = conn.execute(
        """SELECT id,path,value_json FROM sources
           LEFT JOIN settings ON key='source-directory:' || id
           WHERE enabled=1 ORDER BY length(path) DESC,id"""
    )
    return [
        {"id": row["id"], "path": row["path"],
         "identity": json.loads(row["value_json"])["identity"] if row["value_json"] else None}
        for row in rows if selected is None or row["id"] in selected
    ]
