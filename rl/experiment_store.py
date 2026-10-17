"""Small persistent run store shared by the API, CLI and isolated worker."""
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
ACTIVE = {"queued", "training", "evaluating"}


def replace_file(source: Path, target: Path, *, attempts: int = 40) -> None:
    """Atomically move ``source`` over ``target``.

    On Windows, replacing a file fails with ``PermissionError`` while another
    process (a polling dashboard, antivirus, cloud sync) briefly has it open.
    Retry for up to about 4 seconds instead of failing the training run.
    """
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                Path(source).unlink(missing_ok=True)
                raise
            time.sleep(0.1)


def write_json(path: Path, value: object, *, attempts: int = 40) -> None:
    """Atomically replace ``path`` with ``value`` as JSON."""
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    replace_file(temporary, path, attempts=attempts)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def process_alive(pid: int | None) -> bool:
    """Read process liveness; access denied means unknown, never proof of death."""
    if pid is None:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() != 87  # invalid PID; denied is inconclusive
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # POSIX liveness check only; never used on Windows.
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_path(run_id: str) -> Path:
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Invalid run ID.")
    path = RUNS / run_id
    if not (path / "status.json").is_file():
        raise FileNotFoundError("Unknown training run.")
    return path
