"""Read-only Windows volume metadata and drive-letter remap hints."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

_SEM_FAILCRITICALERRORS = 0x0001
_IOCTL_STORAGE_QUERY_PROPERTY = 0x2D1400


@dataclass(frozen=True)
class VolumeInfo:
    drive_letter: str | None = None
    label: str | None = None
    serial: str | None = None
    drive_type: str = "unknown"


def _volume_identity(root: str) -> tuple[str | None, str | None]:
    kernel = ctypes.windll.kernel32
    label = ctypes.create_unicode_buffer(261)
    serial = wintypes.DWORD()
    # Empty drives should return an error without opening a Windows dialog.
    mode = kernel.GetThreadErrorMode()
    changed = kernel.SetThreadErrorMode(mode | _SEM_FAILCRITICALERRORS, None)
    try:
        if not kernel.GetVolumeInformationW(root, label, len(label), ctypes.byref(serial), None, None, None, 0):
            return None, None
        return label.value or None, f"{serial.value:08X}"
    finally:
        if changed:
            kernel.SetThreadErrorMode(mode, None)


def _fixed_media_type(letter: str) -> str:
    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.DeviceIoControl.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    )
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    # Open the volume with zero desired access for a metadata-only query.
    device = kernel.CreateFileW("\\\\.\\" + letter, 0, 3, None, 3, 0, None)
    if device in (None, wintypes.HANDLE(-1).value):
        return "fixed"
    try:
        # STORAGE_PROPERTY_QUERY: StorageDeviceSeekPenaltyProperty, PropertyStandardQuery.
        query = (wintypes.DWORD * 3)(7, 0, 0)
        descriptor = (ctypes.c_ubyte * 12)()
        returned = wintypes.DWORD()
        if kernel.DeviceIoControl(
            device, _IOCTL_STORAGE_QUERY_PROPERTY, query, ctypes.sizeof(query),
            descriptor, len(descriptor), ctypes.byref(returned), None
        ) and returned.value >= 9:
            # Two DWORD header fields precede the IncursSeekPenalty byte.
            return "hdd" if descriptor[8] else "ssd"
        return "fixed"
    finally:
        kernel.CloseHandle(device)


def volume_info(path: str) -> VolumeInfo:
    if os.name != "nt":
        return VolumeInfo()
    root = Path(path).anchor
    drive = Path(path).drive
    letter = drive.upper() if len(drive) == 2 and drive.endswith(":") else None
    drive_type = {2: "removable", 3: "fixed", 4: "network"}.get(
        ctypes.windll.kernel32.GetDriveTypeW(root), "unknown"
    )
    label, serial = _volume_identity(root)
    if drive_type == "fixed" and letter:
        drive_type = _fixed_media_type(letter)
    return VolumeInfo(letter, label, serial, drive_type)


def volume_serial(path: str) -> str | None:
    return _volume_identity(Path(path).anchor)[1] if os.name == "nt" else None


def remapped_paths(path: str, serial: str) -> list[str]:
    if os.name != "nt":
        return []
    original_drive, suffix = os.path.splitdrive(path)
    if len(original_drive) != 2 or not original_drive.endswith(":"):
        return []
    return [
        os.path.splitdrive(root)[0] + suffix
        for root in os.listdrives()
        if os.path.splitdrive(root)[0].casefold() != original_drive.casefold()
        and volume_serial(root) == serial
    ]
