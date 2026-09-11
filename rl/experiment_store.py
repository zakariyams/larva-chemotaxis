"""Small persistent run store shared by the API, CLI and isolated worker."""
import json
import os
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


def run_path(run_id: str) -> Path:
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Invalid run ID.")
    path = RUNS / run_id
    if not (path / "status.json").is_file():
        raise FileNotFoundError("Unknown training run.")
    return path
