"""Filesystem safety guards (lead-owned). Implements S-1, S-6, S-7, S-8.

Every module that touches the filesystem MUST go through these helpers:
- Reading source files: ``open_source_readonly``.
- Writing anything outside the app data dir: only ``export`` via ``create_new_file``.
- Never call os.remove / unlink / shutil.rmtree / os.replace on any path that is not
  inside the app data dir, except for export staging files owned by this
  process or identified by the export recovery journal.
"""
from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import BinaryIO, Iterable


class SafetyError(RuntimeError):
    """Raised when an operation would violate a mandatory safety requirement."""

if os.name == "nt":
    import ctypes as ct
    from ctypes import wintypes as win
    import msvcrt

    _kernel = ct.WinDLL("kernel32", use_last_error=True)

    def _win_api(name, result, *args):
        function = getattr(_kernel, name)
        function.restype = result
        function.argtypes = args
        return function

    _create = _win_api("CreateFileW", win.HANDLE, win.LPCWSTR, win.DWORD, win.DWORD,
                       win.LPVOID, win.DWORD, win.DWORD, win.HANDLE)
    _close = _win_api("CloseHandle", win.BOOL, win.HANDLE)
    _final_path = _win_api("GetFinalPathNameByHandleW", win.DWORD, win.HANDLE,
                           win.LPWSTR, win.DWORD, win.DWORD)
    _get_info = _win_api("GetFileInformationByHandleEx", win.BOOL, win.HANDLE,
                         ct.c_int, win.LPVOID, win.DWORD)
    _set_info = _win_api("SetFileInformationByHandle", win.BOOL, win.HANDLE,
                         ct.c_int, win.LPVOID, win.DWORD)

    _ntdll = ct.WinDLL("ntdll")

    class _UnicodeString(ct.Structure):
        _fields_ = [("length", win.USHORT), ("maximum", win.USHORT), ("buffer", win.LPWSTR)]

    class _ObjectAttributes(ct.Structure):
        _fields_ = [("length", win.ULONG), ("root", win.HANDLE), ("name", ct.POINTER(_UnicodeString)),
                    ("attributes", win.ULONG), ("security", win.LPVOID), ("quality", win.LPVOID)]

    class _IoStatus(ct.Structure):
        _fields_ = [("status", ct.c_void_p), ("information", ct.c_size_t)]

    _nt_create = _ntdll.NtCreateFile
    _nt_create.restype = win.LONG
    _nt_create.argtypes = [ct.POINTER(win.HANDLE), win.DWORD, ct.POINTER(_ObjectAttributes),
                           ct.POINTER(_IoStatus), win.LPVOID, win.ULONG, win.ULONG, win.ULONG,
                           win.ULONG, win.LPVOID, win.ULONG]
    _nt_set = _ntdll.NtSetInformationFile
    _nt_set.restype = win.LONG
    _nt_set.argtypes = [win.HANDLE, ct.POINTER(_IoStatus), win.LPVOID, win.ULONG, win.ULONG]
    _nt_error = _ntdll.RtlNtStatusToDosError
    _nt_error.argtypes = [win.LONG]
    _nt_error.restype = win.ULONG
    _flush = _win_api("FlushFileBuffers", win.BOOL, win.HANDLE)
    _drive_type = _win_api("GetDriveTypeW", win.UINT, win.LPCWSTR)
    _volume_info = _win_api("GetVolumeInformationByHandleW", win.BOOL, win.HANDLE, win.LPWSTR,
                            win.DWORD, win.LPVOID, win.LPVOID, win.LPVOID, win.LPWSTR, win.DWORD)

    _READ = 0x80000000
    _WRITE = 0x40000000
    _DELETE = 0x00010000
    _READ_ATTRIBUTES = 0x80
    _LIST_DIRECTORY = 0x01
    _SHARE_READ_WRITE = 3
    _APPEND_DATA = 0x04
    _SHARE_READ = 1
    _SHARE_ALL = 7
    _CREATE_NEW = 1
    _OPEN_EXISTING = 3
    _OPEN_REPARSE_POINT = 0x00200000
    _BACKUP_SEMANTICS = 0x02000000

    class _FileId(ct.Structure):
        _fields_ = [("volume", ct.c_uint64), ("identifier", ct.c_ubyte * 16)]

    def _open_windows(path, access, share, disposition, flags):
        handle = _create(os.fspath(path), access, share, None, disposition, flags, None)
        if handle == ct.c_void_p(-1).value:
            error = ct.get_last_error()
            if error in (80, 183):
                raise FileExistsError(path)
            raise ct.WinError(error)
        return handle

    def _relative_open(parent, name, access, share, disposition, *, directory=False):
        if not name or name in (".", "..") or name.rstrip(" .") != name or any(c in name for c in "\\/:\x00"):
            raise SafetyError(f"Unsafe path component: {name!r}")
        buffer = ct.create_unicode_buffer(name)
        length = len(name.encode("utf-16-le"))
        string = _UnicodeString(length, length + 2, ct.cast(buffer, win.LPWSTR))
        attributes = _ObjectAttributes(ct.sizeof(_ObjectAttributes), parent, ct.pointer(string),
                                       0x1040, None, None)  # OBJ_DONT_REPARSE | OBJ_CASE_INSENSITIVE
        handle, status = win.HANDLE(), _IoStatus()
        options = 0x20 | (0x1 if directory else 0x40)  # synchronous, directory or nondirectory
        result = _nt_create(ct.byref(handle), access | 0x100000, ct.byref(attributes), ct.byref(status),
                            None, 0, share, disposition, options, None, 0)
        if result < 0:
            error = _nt_error(result)
            if error == 4395:
                raise SafetyError(f"Refusing reparse point: {name}")
            if error in (80, 183):
                raise FileExistsError(name)
            raise ct.WinError(error)
        return handle.value

    def _windows_stream(path, access, share, disposition, mode, flags, *, guarded=False):
        if guarded:
            with guarded_windows_directory(Path(path).parent) as parent:
                handle = _relative_open(parent, Path(path).name, access, share,
                                        2 if disposition == _CREATE_NEW else 1)
        else:
            handle = _open_windows(path, access, share, disposition, _OPEN_REPARSE_POINT)
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_BINARY | flags)
        except BaseException:
            _close(handle)
            raise
        try:
            return os.fdopen(fd, mode, buffering=0)
        except BaseException:
            os.close(fd)
            raise


_directory_handles = ContextVar("directory_handles", default=None)


@contextmanager
def guarded_windows_directory(folder, *, create=False):
    """Open components from the closest pinned ancestor, without following reparse points."""
    target = Path(os.path.abspath(folder))
    existing = _directory_handles.get() or {}
    owned = {}
    token = None
    try:
        chain = [*reversed(target.parents), target]
        for index in range(len(chain) - 1, -1, -1):
            if chain[index] in existing:
                handle = existing[chain[index]]
                start = index + 1
                break
        else:
            handle = _pin_dir_handle(chain[0])
            owned[chain[0]] = handle
            start = 1
        if not _handle_is_plain_dir(handle):
            raise SafetyError(f"Unsafe pinned directory for {target}")
        for component in chain[start:]:
            handle = _relative_open(handle, component.name, _LIST_DIRECTORY | _READ_ATTRIBUTES,
                                    _SHARE_READ_WRITE, 3 if create else 1, directory=True)
            owned[component] = handle
            if not _handle_is_plain_dir(handle):
                raise SafetyError(f"Unsafe directory component: {component}")
        token = _directory_handles.set(existing | owned)
        yield handle
    finally:
        if token is not None:
            _directory_handles.reset(token)
        for handle in reversed(tuple(owned.values())):
            _close(handle)


def require_local_archive_volume(path):
    """Managed writes are supported on local Windows NTFS volumes."""
    if os.name != "nt":
        raise SafetyError("Managed archives require Windows handle-level protections")
    path = Path(path)
    if _drive_type(path.anchor) not in (2, 3):  # removable, fixed
        raise SafetyError("Managed archive updates require a local NTFS volume")
    with guarded_windows_directory(path) as handle:
        filesystem = ct.create_unicode_buffer(32)
        if not _volume_info(handle, None, 0, None, None, None, filesystem, len(filesystem)):
            raise ct.WinError(ct.get_last_error())
        if filesystem.value != "NTFS":
            raise SafetyError("Managed archive updates require a local NTFS volume")


@contextmanager
def hold_app_instance(app_dir):
    """Prevent overlapping server processes from opening the same library registry."""
    path = Path(app_dir) / ".server.lock"
    if os.name == "nt":
        with guarded_windows_directory(path.parent, create=True) as parent:
            try:
                handle = _relative_open(parent, path.name, _WRITE, 0, 3)
            except PermissionError as exc:
                raise SafetyError(f"Cannot lock ImageVault data directory {app_dir}: {exc}") from exc
            try:
                yield
            finally:
                _close(handle)
    else:
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)


def flush_published_file(handle):
    """Request a flush on the same handle used to publish the staging file."""
    if os.name == "nt":
        if not _flush(msvcrt.get_osfhandle(handle.fileno())):
            raise ct.WinError(ct.get_last_error())
    else:
        os.fsync(handle.fileno())


def file_final_path(handle: BinaryIO) -> Path:
    if os.name != "nt":
        return Path(f"/proc/self/fd/{handle.fileno()}").resolve(strict=True)
    raw = msvcrt.get_osfhandle(handle.fileno())
    size = _final_path(raw, None, 0, 0)
    if not size:
        raise ct.WinError(ct.get_last_error())
    buffer = ct.create_unicode_buffer(size)
    length = _final_path(raw, buffer, size, 0)
    if not length:
        raise ct.WinError(ct.get_last_error())
    if length >= size:
        raise SafetyError("Open file changed paths during verification")
    path = buffer.value
    if path.startswith("\\\\?\\UNC\\"):
        path = "\\\\" + path[8:]
    elif path.startswith("\\\\?\\"):
        path = path[4:]
    return Path(path)


def is_reparse(info) -> bool:
    return (stat.S_ISLNK(info.st_mode)
            or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def file_identity(handle: BinaryIO) -> tuple[int, int]:
    if os.name == "nt":
        return _windows_identity(msvcrt.get_osfhandle(handle.fileno()))
    info = os.fstat(handle.fileno())
    if not info.st_ino:
        raise SafetyError("Cannot establish file identity")
    return info.st_dev, info.st_ino


def _windows_identity(handle):
    info = _FileId()
    if not _get_info(handle, 18, ct.byref(info), ct.sizeof(info)):  # FileIdInfo
        raise ct.WinError(ct.get_last_error())
    identifier = int.from_bytes(bytes(info.identifier), "little")
    if not identifier:
        raise SafetyError("Cannot establish file identity")
    return info.volume, identifier


def directory_identity(path) -> tuple[int, int]:
    """Identify a directory even when its UNC path differs from another alias."""
    if os.name == "nt":
        handle = _open_windows(path, _READ_ATTRIBUTES, _SHARE_ALL, _OPEN_EXISTING, _BACKUP_SEMANTICS)
        try:
            return _windows_identity(handle)
        finally:
            _close(handle)
    info = Path(path).stat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise SafetyError(f"Cannot establish directory identity: {path}")
    return info.st_dev, info.st_ino


@contextmanager
def pin_directory(path):
    """Hold a Windows directory in place and deny changes to its reparse data."""
    handle = None
    if os.name == "nt":
        # FILE_LIST_DIRECTORY so the share mode is enforced (attribute-only opens bypass sharing checks);
        # no FILE_SHARE_DELETE: the directory cannot be renamed, deleted or replaced while pinned.
        handle = _open_windows(path, _LIST_DIRECTORY | _READ_ATTRIBUTES, _SHARE_READ_WRITE, _OPEN_EXISTING,
                               _BACKUP_SEMANTICS | _OPEN_REPARSE_POINT)
    try:
        info = Path(path).lstat()
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise SafetyError(f"Unsafe directory: {path}")
        yield
    finally:
        if handle is not None:
            _close(handle)


def open_manifest_file(path, *, append: bool) -> BinaryIO:
    if os.name == "nt":
        return _windows_stream(path, _READ | (_APPEND_DATA if append else _WRITE), _SHARE_READ,
                               _OPEN_EXISTING if append else _CREATE_NEW,
                               "a+b" if append else "r+b", os.O_APPEND if append else os.O_RDWR, guarded=True)
    flags = os.O_APPEND if append else os.O_CREAT | os.O_EXCL
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | flags, 0o600)
    return os.fdopen(fd, "a+b" if append else "r+b", buffering=0)


def open_export_stage(path) -> BinaryIO:
    if os.name == "nt":
        return _windows_stream(path, _READ | _DELETE, 0, _OPEN_EXISTING, "rb", os.O_RDONLY, guarded=True)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    return os.fdopen(fd, "rb", buffering=0)


def remove_export_stage(handle: BinaryIO, path, *, published_link=False) -> None:
    """Remove a single app-created stage by its handle on Windows."""
    info = os.fstat(handle.fileno())
    if (not stat.S_ISREG(info.st_mode) or is_reparse(info)
            or info.st_nlink != (2 if published_link else 1) or file_final_path(handle) != path):
        raise SafetyError(f"Export staging file changed: {path}")
    if os.name == "nt":
        delete = ct.c_ubyte(1)
        if not _set_info(msvcrt.get_osfhandle(handle.fileno()), 4, ct.byref(delete), ct.sizeof(delete)):
            raise ct.WinError(ct.get_last_error())
    else:
        if not os.path.samestat(info, path.lstat()):
            raise SafetyError(f"Export staging file changed: {path}")
        path.unlink()


def publish_export_stage(handle: BinaryIO, stage: Path, destination: Path) -> None:
    """Publish the verified staging file without replacing an existing name."""
    if os.name != "nt":
        if not os.path.samestat(os.fstat(handle.fileno()), stage.lstat()):
            raise SafetyError(f"Export staging file changed: {stage}")
        os.link(stage, destination, follow_symlinks=False)
        remove_export_stage(handle, stage, published_link=True)
        return

    _rename_by_handle(handle, destination)
    flush_published_file(handle)


def norm(p: str | os.PathLike) -> str:
    """Normalized absolute, case-folded path for containment comparisons (Windows)."""
    full = os.path.normcase(os.path.abspath(os.fspath(p)))
    if not os.path.splitdrive(full)[1].strip("\\/"):
        # A drive or share root keeps its separator: "C:" alone means "current folder on C:", so a second
        # norm() (or any path API) would resolve it somewhere else.
        return full if full.endswith(("\\", "/")) else full + os.sep
    return full.rstrip("\\/")


def is_within(child: str | os.PathLike, parent: str | os.PathLike) -> bool:
    c, p = norm(child), norm(parent)
    if c == p:
        return True
    p_sep = p if p.endswith(os.sep) else p + os.sep
    return c.startswith(p_sep)


def open_source_readonly(path: str | os.PathLike, *, allow_cloud_downloads: bool = False) -> BinaryIO:
    """S-1: the ONLY way to open a source file. Binary read-only, no write handle."""
    if os.name == "nt":
        from .scanner.identity import CloudOnlyFile, UnsafePath, file_attributes, requires_cloud_download
        attributes, tag = file_attributes(path)
        if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT and tag & 0x20000000:
            raise UnsafePath(f"Refusing redirected source file: {path}")
        if not allow_cloud_downloads and requires_cloud_download(attributes):
            raise CloudOnlyFile(f"Skipped cloud-only file: {path}")
    return open(path, "rb", buffering=0)


def validate_source_root(path: str | os.PathLike, *, data_dir: str | os.PathLike,
                         destinations: Iterable[str | os.PathLike]) -> None:
    """S-7: reject sources that overlap the app data dir or any export destination."""
    if any(is_within(os.path.realpath(path), root) for root in _app_roots(data_dir)):
        raise SafetyError(f"Source {path!r} is inside the application data directory")
    # A source that *contains* the data dir is allowed (e.g. C:\); the scanner prunes the
    # data dir and every destination via ``forbidden_scan_roots``.
    other_destinations, _ = _other_library_boundaries(data_dir)
    for d in (*destinations, *other_destinations):
        if is_within(path, d) or is_within(d, path):
            raise SafetyError(f"Source {path!r} overlaps export destination {d!r}")


def validate_destination_root(dest: str | os.PathLike, *, sources: Iterable[str | os.PathLike],
                              data_dir: str | os.PathLike) -> None:
    """S-7: a destination may not equal or contain any source root, nor overlap the data dir.

    A destination *inside* a source (e.g. source ``D:\\``, dest ``D:\\Library``) is allowed:
    it is registered as an export root and the scanner always prunes it
    (see ``forbidden_scan_roots``).
    """
    for s in sources:
        if is_within(s, dest):
            raise SafetyError(f"Destination {dest!r} contains (or equals) source {s!r}")
    roots = _app_roots(data_dir)
    for root in roots:
        if is_within(dest, root) or is_within(root, dest):
            raise SafetyError(f"Destination {dest!r} overlaps application storage {root!r}")
    _, other_sources = _other_library_boundaries(data_dir)
    for root in other_sources:
        if is_within(dest, root) or is_within(root, dest):
            raise SafetyError(f"Destination {dest!r} overlaps a source in another library: {root!r}")
    from .export.paths import check_alias_overlap
    check_alias_overlap(Path(os.path.realpath(dest)),
                        [Path(root) for root in (*roots, *other_sources) if Path(root).exists()])


def _app_roots(data_dir):
    from .config import get_settings
    from .libraries import library_path, registry

    settings = get_settings()
    roots = [data_dir, settings.app_dir, settings.models_dir]
    roots.extend(library_path(settings, entry["id"]) for entry in registry(settings)["libraries"])
    return list(dict.fromkeys(norm(os.path.realpath(root)) for root in roots))


def _other_library_boundaries(data_dir):
    from .config import get_settings
    from .libraries import inactive_connection, library_path, registry

    settings = get_settings()
    if norm(settings.data_dir) != norm(data_dir):
        return [], []
    data = registry(settings)
    roots = {norm(os.path.realpath(path)) for path in data.get("reserved_export_roots", [])}
    sources = set()
    for entry in data["libraries"]:
        key = entry["id"]
        if library_path(settings, key) == settings.data_dir:
            continue
        try:
            with inactive_connection(settings, key) as db:
                roots.update(norm(os.path.realpath(path)) for path in reserved_export_roots(db))
                sources.update(norm(os.path.realpath(row[0])) for row in db.execute("SELECT path FROM sources"))
        except FileNotFoundError:
            continue
    return sorted(roots), sorted(sources)


def forbidden_scan_roots(conn, data_dir: str | os.PathLike) -> list[str]:
    """Directories the scanner must never descend into: app data dir + every export root."""
    roots = _app_roots(data_dir)
    other_roots, _ = _other_library_boundaries(data_dir)
    roots.extend(other_roots)
    try:
        roots.extend(norm(d) for d in reserved_export_roots(conn))
    except Exception:  # table may not exist in exotic test setups
        pass
    return roots


def reserved_export_roots(conn) -> list[str]:
    roots = [row[0] for row in conn.execute(
        "SELECT DISTINCT dest_root FROM exports WHERE state <> 'planned'")]
    # Export folders remembered across a library reset (maintenance.RESERVED_ROOTS_KEY).
    row = conn.execute("SELECT value_json FROM settings WHERE key='reserved_export_roots'").fetchone()
    if row:
        import json
        roots.extend(r for r in json.loads(row[0]) if r not in roots)
    roots.extend(r for r in managed_archive_roots(conn) if r not in roots)   # v0.4.0
    return roots


def create_new_file(path: str | os.PathLike, *, staged=False) -> BinaryIO:
    """S-6: exclusive-create. Raises FileExistsError instead of overwriting."""
    if staged:
        if os.name == "nt":
            return _windows_stream(path, _READ | _WRITE | _DELETE, 0, _CREATE_NEW, "r+b", os.O_RDWR, guarded=True)
        return open(path, "x+b", buffering=0)
    if os.name == "nt":
        with guarded_windows_directory(Path(path).parent, create=True):
            return _windows_stream(path, _WRITE, _SHARE_READ, _CREATE_NEW, "wb", os.O_WRONLY, guarded=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return open(path, "xb")


def assert_app_owned(path: str | os.PathLike, data_dir: str | os.PathLike) -> None:
    """Guard for any deletion: only app-owned files under the data dir may be removed."""
    if not is_within(path, data_dir):
        raise SafetyError(f"Refusing to modify non-app-owned path {path!r}")


# ----------------------------------------------------------------------------- v0.4.0 managed archives
def _rename_by_handle(handle: BinaryIO, destination: Path) -> None:
    """Rename the open file to ``destination`` without ever replacing an existing name."""
    if os.name != "nt":
        raise NotImplementedError

    name = destination.name
    encoded_length = len(name.encode("utf-16-le"))

    class RenameInfo(ct.Structure):
        _fields_ = [("flags", win.DWORD), ("root", win.HANDLE), ("length", win.DWORD),
                    ("name", win.WCHAR * (encoded_length // 2 + 1))]

    with guarded_windows_directory(destination.parent) as parent:
        rename = RenameInfo(0, parent, encoded_length, name)
        status = _IoStatus()
        result = _nt_set(msvcrt.get_osfhandle(handle.fileno()), ct.byref(status), ct.byref(rename),
                         ct.sizeof(rename), 10)  # FileRenameInformation
        if result < 0:
            error = _nt_error(result)
            if error in (80, 183):
                raise FileExistsError(destination)
            raise ct.WinError(error)


def ensure_managed_dir(root: str | os.PathLike, directory: str | os.PathLike) -> Path:
    """Create ``directory`` (inside the managed archive ``root``) component by component, refusing any
    existing component that is not a plain directory (junctions, symlinks, files)."""
    root_p, target = Path(root), Path(directory)
    if not is_within(target, root_p):
        raise SafetyError(f"Refusing directory outside the managed archive: {target}")
    info = root_p.lstat()
    if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise SafetyError(f"Unsafe archive root: {root_p}")
    current = root_p
    for part in target.relative_to(root_p).parts if norm(target) != norm(root_p) else ():
        current = current / part
        try:
            if os.name == "nt":
                with guarded_windows_directory(current, create=True):
                    pass
            else:
                os.mkdir(current)
        except FileExistsError:
            pass
        info = current.lstat()
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise SafetyError(f"Unsafe directory inside the managed archive: {current}")
    return target


def hash_handle(handle: BinaryIO, chunk: int = 8 << 20) -> str:
    import blake3
    handle.seek(0)
    digest = blake3.blake3()
    while block := handle.read(chunk):
        digest.update(block)
    return digest.hexdigest()


def open_managed_file(path: str | os.PathLike, *, flushable=False) -> BinaryIO:
    """Open an archive file for an identity-pinned change: read + delete access; other processes may read
    it but cannot write, rename or delete it while the handle is open. Never follows reparse points."""
    if os.name == "nt":
        access = _READ | _DELETE | (_WRITE if flushable else 0)
        return _windows_stream(path, access, _SHARE_READ, _OPEN_EXISTING, "rb", os.O_RDONLY, guarded=True)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    return os.fdopen(fd, "rb", buffering=0)


def check_managed_file(handle: BinaryIO, path: str | os.PathLike, *, identity=None, blake3_hex=None) -> tuple[int, int]:
    """Verify, through the open handle, that it is the expected plain file (single link, final path, identity,
    full BLAKE3). Raises SafetyError on any mismatch. Returns the identity."""
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode) or is_reparse(info) or info.st_nlink != 1:
        raise SafetyError(f"Managed file is not a plain single-link file: {path}")
    if norm(file_final_path(handle)) != norm(os.path.abspath(path)):
        raise SafetyError(f"Managed file path changed: {path}")
    current = file_identity(handle)
    if identity is not None and list(current) != list(identity):
        raise SafetyError(f"Managed file identity changed: {path}")
    if blake3_hex is not None and hash_handle(handle) != blake3_hex:
        raise SafetyError(f"Managed file content changed: {path}")
    return current


if os.name == "nt":
    class _FileBasicInfo(ct.Structure):
        _fields_ = [("creation", ct.c_int64), ("access", ct.c_int64), ("write", ct.c_int64),
                    ("change", ct.c_int64), ("attributes", win.DWORD)]


_ATTR_DIRECTORY = 0x10
_ATTR_REPARSE = 0x400

# Serializes boundary validation + registration of sources and managed archives (one process).
boundary_lock = __import__("threading").RLock()


def _handle_is_plain_dir(handle) -> bool:
    info = _FileBasicInfo()
    if not _get_info(handle, 0, ct.byref(info), ct.sizeof(info)):     # FileBasicInfo
        raise ct.WinError(ct.get_last_error())
    return bool(info.attributes & _ATTR_DIRECTORY) and not info.attributes & _ATTR_REPARSE


def _pin_dir_handle(path):
    """Open ``path`` itself (never a reparse target), denying rename/delete by others, and prove through the
    handle that the opened object is a plain directory."""
    # FILE_LIST_DIRECTORY matters: opens with attribute-only access skip sharing checks entirely.
    # Write sharing must stay allowed: Windows opens the target directory for write when renaming into it
    # (denying it also blocks our own rename). All writes use the verified directory handles as anchors.
    handle = _open_windows(path, _LIST_DIRECTORY | _READ_ATTRIBUTES, _SHARE_READ_WRITE, _OPEN_EXISTING,
                           _BACKUP_SEMANTICS | _OPEN_REPARSE_POINT)
    try:
        plain = _handle_is_plain_dir(handle)
    except BaseException:
        _close(handle)
        raise
    if not plain:
        _close(handle)
        raise SafetyError(f"Unsafe directory (reparse point or not a directory): {path}")
    return handle


class _Pins:
    def __init__(self, root):
        self.root, self.handles = root, []

    def verify(self) -> None:
        """Every pinned directory is still a plain directory (checked through its own handle)."""
        for path, handle in self.handles:
            if not _handle_is_plain_dir(handle):
                raise SafetyError(f"A managed-archive directory changed into a reparse point: {path}")


@contextmanager
def _pin_tree(root, *paths, root_identity=None, create=False):
    if os.name != "nt":
        raise SafetyError("Managed archives require Windows handle-level protections")
    root_p = Path(os.path.abspath(root))
    pins = _Pins(root_p)
    with guarded_windows_directory(root_p) as root_handle:
        pins.handles.append((root_p, root_handle))
        if root_identity is not None and list(_windows_identity(root_handle)) != list(root_identity):
            raise SafetyError(f"Managed archive root identity changed (different drive or folder?): {root_p}")
        directories = {root_p: root_handle}
        try:
            for path in paths:
                target = Path(os.path.abspath(path))
                if not is_within(target, root_p) or target == root_p:
                    raise SafetyError(f"Refusing managed-archive path outside {root_p}: {target}")
                current = root_p
                for part in target.parent.relative_to(root_p).parts:
                    parent = current
                    current = current / part
                    if current in directories:
                        continue
                    handle = _relative_open(directories[parent], part, _LIST_DIRECTORY | _READ_ATTRIBUTES,
                                            _SHARE_READ_WRITE, 3 if create else 1, directory=True)
                    pins.handles.append((current, handle))
                    if not _handle_is_plain_dir(handle):
                        raise SafetyError(f"Unsafe directory: {current}")
                    directories[current] = handle
            token = _directory_handles.set((_directory_handles.get() or {}) | directories)
            try:
                yield pins
                pins.verify()
            finally:
                _directory_handles.reset(token)
        finally:
            for _, handle in reversed(pins.handles[1:]):
                _close(handle)


@contextmanager
def pinned_tree(root: str | os.PathLike, *paths: str | os.PathLike, root_identity=None, create: bool = False):
    """Hold the managed archive ``root`` and every directory between it and each path's parent open for the
    duration of a change, so none of them can be renamed, deleted or replaced meanwhile.

    Components are opened relative to retained directory handles with reparse traversal refused;
    the root handle's identity must equal ``root_identity`` when given (a different drive mounted at the same
    letter, or a replaced root, is refused). ``create`` makes missing directories under an already pinned
    parent. On exit every pinned directory is re-checked; a directory that became a reparse point raises
    SafetyError (callers then reconcile by identity). Windows only: managed archives refuse to run elsewhere."""
    with _pin_tree(root, *paths, root_identity=root_identity, create=create) as pins:
        yield pins.root


def move_managed_file(root: str | os.PathLike, src: str | os.PathLike, dst: str | os.PathLike, *,
                      identity=None, blake3_hex: str | None = None, root_identity=None) -> tuple[int, int]:
    """Move/rename one owned file inside a managed archive ``root`` (also used for quarantine and restore).

    The root and every directory on both paths are pinned for the whole operation and re-checked through their
    handles right before and right after the rename. The file is opened once (deny write/delete to others),
    verified through that handle (plain file, single link, final path, identity, full BLAKE3), then renamed by
    handle with ReplaceIfExists=FALSE, so an existing destination raises FileExistsError and is never
    overwritten. If the file arrives anywhere but ``dst`` it is moved straight back to ``src`` through the same
    handle and SafetyError is raised. Returns the (unchanged) file identity. Never deletes."""
    src_p, dst_p = Path(os.path.abspath(src)), Path(os.path.abspath(dst))
    with _pin_tree(root, src_p, root_identity=root_identity) as src_pins:
        with open_managed_file(src_p, flushable=True) as handle:
            ident = check_managed_file(handle, src_p, identity=identity, blake3_hex=blake3_hex)
            # Destination folders are created only after the source is verified, each under a pinned parent.
            with _pin_tree(root, dst_p, root_identity=root_identity, create=True) as dst_pins:
                src_pins.verify()
                dst_pins.verify()
                _rename_by_handle(handle, dst_p)
                flush_published_file(handle)
                arrived = norm(file_final_path(handle)) == norm(dst_p) and list(file_identity(handle)) == list(ident)
                try:
                    src_pins.verify()
                    dst_pins.verify()
                except SafetyError:
                    arrived = False
                if not arrived:
                    try:
                        _rename_by_handle(handle, src_p)
                        flush_published_file(handle)
                    except OSError as exc:
                        raise SafetyError(f"Managed file did not arrive at {dst_p} and could not be moved back "
                                          f"(now at {file_final_path(handle)}): {exc}") from exc
                    raise SafetyError(f"Managed file did not arrive at {dst_p}; moved back to {src_p}")
            return ident


def managed_archive_roots(conn) -> list[str]:
    """Roots of managed archives registered in this library (scanner prunes them like export roots)."""
    try:
        return [row[0] for row in conn.execute("SELECT root FROM managed_archives")]
    except Exception:   # table absent before schema 5
        return []


def all_managed_archive_roots(conn, data_dir) -> list[str]:
    """Managed archive roots of this library (``conn``) and of every other registered library."""
    from .config import get_settings
    from .libraries import inactive_connection, library_path, registry
    roots = list(managed_archive_roots(conn))
    settings = get_settings()
    if norm(settings.data_dir) == norm(data_dir):
        for entry in registry(settings)["libraries"]:
            if library_path(settings, entry["id"]) == settings.data_dir:
                continue
            try:
                with inactive_connection(settings, entry["id"]) as db:
                    roots.extend(managed_archive_roots(db))
            except FileNotFoundError:
                continue
    return list(dict.fromkeys(roots))


def refuse_managed_archive_overlap(path, conn, data_dir, *, allow_root: str | None = None) -> None:
    """Ordinary exports (and new archives) may not overlap any library's managed archive in either direction."""
    from .export.paths import check_alias_overlap

    for root in all_managed_archive_roots(conn, data_dir):
        if allow_root is not None and norm(root) == norm(allow_root):
            continue
        if is_within(path, root) or is_within(root, path):
            raise SafetyError(f"{path!r} overlaps the managed archive {root!r} (this or another library)")
        try:
            archive = Path(root)
            if not archive.exists() and archive.drive.startswith("\\\\"):
                raise SafetyError("Network archive is offline")
            check_alias_overlap(Path(path), [archive])
        except (OSError, SafetyError) as exc:
            raise SafetyError(f"Cannot establish separation from managed archive {root!r}: {exc}") from exc
