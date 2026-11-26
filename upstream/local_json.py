"""Small local JSON snapshots, including Windows delete-sharing for replacement.

CreateFileW FILE_SHARE_DELETE permits atomic rename while readers retain the old
handle. No permissions are changed and no antivirus exceptions are requested.
https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
"""
import json
import os
from pathlib import Path
import time


def open_snapshot(path):
    if os.name != 'nt':
        return open(path, 'rb')
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes, close.restype = [wintypes.HANDLE], wintypes.BOOL
    handle = create(str(Path(path).absolute()), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)
        raise
    return os.fdopen(fd, 'rb')  # closes both fd and the underlying Windows handle


def read_snapshot(path, limit=65536):
    with open_snapshot(path) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('JSON snapshot exceeds size limit')
    value = json.loads(data.decode('utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('JSON snapshot must be an object')
    return value


def write_snapshot(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False) + '\n', encoding='utf-8')
    deadline = time.monotonic() + .03
    while True:
        try:
            replace_snapshot(temporary, path)
            return
        except OSError as exc:
            transient = isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33, 1175)
            if not transient or time.monotonic() >= deadline:
                raise
            time.sleep(.002)


def replace_snapshot(temporary, path):
    if os.name != 'nt':
        os.replace(temporary, path)
        return
    # MoveFileEx (Python os.replace) can reject an open destination even with
    # delete sharing. ReplaceFile supports replacement of that shared snapshot.
    # https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-replacefilew
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    replace = kernel.ReplaceFileW
    replace.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                        wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID]
    replace.restype = wintypes.BOOL
    if replace(str(path.absolute()), str(temporary.absolute()), None, 0, None, None):
        return
    error = ctypes.get_last_error()
    if error == 2:  # first publication; no destination exists yet
        os.replace(temporary, path)
        return
    exception = ctypes.WinError(error)
    exception.filename = str(path)
    raise exception


class LatestSnapshot:
    """A transient sharing failure reuses the exact old packet, never its age."""
    def __init__(self, path):
        self.path = Path(path)
        self.last = None
        self.read_failures = 0
        self.last_error = None

    def read(self):
        try:
            self.last = read_snapshot(self.path)
            self.last_error = None
        except (PermissionError, FileNotFoundError) as exc:
            self.read_failures += 1
            self.last_error = dict(type=type(exc).__name__, errno=exc.errno,
                                   winerror=getattr(exc, 'winerror', None), path=str(self.path))
        return self.last
